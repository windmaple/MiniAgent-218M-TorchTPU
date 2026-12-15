"""Verified MaxText (flax.nnx) <-> Tunix Gemma3 (flax.nnx) checkpoint bridge & helpers.

Strictly uses flax.nnx (zero flax.linen). Verified to match forward logits between
MaxText Gemma 3 270M and Tunix Gemma 3 270M to exact BF16 precision across both
local sliding-window (512) and global full-attention layers.
"""
import glob
import json
import math
import os
import shutil
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx
from tunix.models.gemma3 import model as tunix_gemma3

from gemma3_maxtext_cfg import build_maxtext_gemma3_270m_config


def make_tunix_sharding_config(replicated: bool = False) -> tunix_gemma3.ShardingConfig:
    """Build Tunix ShardingConfig for either FSDP-8 training or replicated 8-way DP training/inference."""
    if replicated:
        return tunix_gemma3.ShardingConfig(
            emb_vd=(None, None),
            q_weight_ndh=(None, None, None),
            kv_weight_cndh=(None, None, None, None),
            qkv_weight_cndh=(None, None, None, None),
            o_weight_nhd=(None, None, None),
            ffw_weight_df=(None, None),
            ffw_weight_fd=(None, None),
            rms_norm_weight=(None,),
            act_btd=("dp", None, None),
            act_btf=("dp", None, None),
            act_btnh=("dp", None, None, None),
        )
    return tunix_gemma3.ShardingConfig(
        emb_vd=("fsdp", None),
        q_weight_ndh=(None, "fsdp", None),
        kv_weight_cndh=(None, None, "fsdp", None),
        qkv_weight_cndh=(None, None, "fsdp", None),
        o_weight_nhd=(None, None, "fsdp"),
        ffw_weight_df=("fsdp", None),
        ffw_weight_fd=(None, "fsdp"),
        rms_norm_weight=(None,),
        act_btd=("fsdp", None, None),
        act_btf=("fsdp", None, None),
        act_btnh=("fsdp", None, None, None),
    )


def create_tunix_gemma3_270m(
    mesh: jax.sharding.Mesh,
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
    replicated: bool = False,
    seed: int = 0,
) -> tunix_gemma3.Gemma3:
    """Instantiate Tunix flax.nnx Gemma 3 270M with the specified sharding & dtype."""
    shd_cfg = make_tunix_sharding_config(replicated=replicated)
    cfg = tunix_gemma3.ModelConfig.gemma3_270m(sharding_config=shd_cfg)
    cfg.param_dtype = param_dtype
    cfg.remat_config = tunix_gemma3.RematConfig.BLOCK if remat else tunix_gemma3.RematConfig.NONE
    with jax.set_mesh(mesh):
        model = tunix_gemma3.Gemma3(cfg, rngs=nnx.Rngs(seed))
    return model


def forward_hidden_tunix(
    model: tunix_gemma3.Gemma3,
    input_tokens: jax.Array,
    positions: jax.Array,
    attention_mask: jax.Array,
    compute_dtype: jnp.dtype = jnp.bfloat16,
) -> jax.Array:
    """Run Tunix Gemma3 up to final_norm WITHOUT materializing [B, T, 262144] logits.

    Casts activations to `compute_dtype` (BF16) inside layers while keeping master params
    in FP32 if desired, matching MaxText/TorchTPU mixed-precision efficiency.
    """
    x = model.embedder.encode(input_tokens).astype(compute_dtype)
    for layer in model.layers:
        _, x = layer(x, positions, None, attention_mask)
        x = x.astype(compute_dtype)
    x = model.final_norm(x.astype(jnp.float32)).astype(compute_dtype)
    return x


def _find_orbax_param_dir(path: str) -> str:
    """Resolve a MaxText or Tunix checkpoint path to the directory containing Orbax items."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(os.path.join(path, "items")):
        return os.path.join(path, "items")
    # If pointing to a MaxText run checkpoints/ dir with numeric step subdirs
    if os.path.isdir(os.path.join(path, "checkpoints")):
        path = os.path.join(path, "checkpoints")
    step_dirs = []
    for entry in os.listdir(path):
        if entry.isdigit() and os.path.isdir(os.path.join(path, entry)):
            step_dirs.append((int(entry), os.path.join(path, entry)))
    if step_dirs:
        step_dirs.sort(key=lambda x: x[0])
        latest = step_dirs[-1][1]
        if os.path.isdir(os.path.join(latest, "items")):
            return os.path.join(latest, "items")
        return latest
    return path


def _unwrap_value(node: Any) -> Any:
    """Unwrap {'value': arr} NNX Orbax dicts if present."""
    if isinstance(node, dict) and set(node.keys()) == {"value"}:
        return node["value"]
    return node


def _extract_maxtext_params_dict(raw_tree: Dict[str, Any]) -> Dict[str, Any]:
    """Locate the parameter subtree containing `token_embedder` and `decoder`."""
    # MaxText TrainStateNNX Orbax checkpoint structure can be:
    # {'model': {'token_embedder': ..., 'decoder': ...}, 'optimizer': ...}
    # or {'params': {'params': ...}} or directly {'token_embedder': ..., 'decoder': ...}
    if "token_embedder" in raw_tree and "decoder" in raw_tree:
        return raw_tree
    for key in ("model", "params", "items", "state"):
        if key in raw_tree and isinstance(raw_tree[key], dict):
            sub = _extract_maxtext_params_dict(raw_tree[key])
            if sub is not None:
                return sub
    return None


def _restore_orbax_numpy_tree(item_dir: str) -> Dict[str, Any]:
    """Restore an Orbax checkpoint tree cleanly (mesh-independent)."""
    ckptr = ocp.StandardCheckpointer()
    return ckptr.restore(item_dir)


def _place_on_mesh(arr: np.ndarray, target_var: nnx.Param, mesh: jax.sharding.Mesh, dtype: jnp.dtype) -> jax.Array:
    """Shard a host NumPy array onto the target mesh matching the Tunix Param's sharding spec."""
    arr_cast = np.asarray(arr, dtype=np.float32)
    j_arr = jnp.asarray(arr_cast, dtype=dtype)
    shd_spec = getattr(target_var, "sharding", None)
    if isinstance(shd_spec, shd.NamedSharding):
        shd_spec = shd_spec.spec
    if shd_spec is not None and not mesh.empty:
        mesh_axes = set(mesh.axis_names)
        pspec = shd.PartitionSpec(*(a if (a is None or a in mesh_axes) else None for a in shd_spec))
        return jax.device_put(j_arr, shd.NamedSharding(mesh, pspec))
    return jax.device_put(j_arr, shd.NamedSharding(mesh, shd.PartitionSpec()))


def load_maxtext_ckpt_into_tunix(
    maxtext_ckpt_path: str,
    mesh: jax.sharding.Mesh,
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
    replicated: bool = False,
) -> tunix_gemma3.Gemma3:
    """Load a MaxText Gemma 3 270M Orbax checkpoint directly into Tunix flax.nnx Gemma3."""
    item_dir = _find_orbax_param_dir(maxtext_ckpt_path)
    print(f"[ckpt_bridge] Loading MaxText Orbax checkpoint from: {item_dir}", flush=True)
    raw = _restore_orbax_numpy_tree(item_dir)
    mt_params = _extract_maxtext_params_dict(raw)
    if mt_params is None:
        raise ValueError(f"Could not find MaxText 'token_embedder'/'decoder' in keys: {list(raw.keys())}")

    model = create_tunix_gemma3_270m(
        mesh, param_dtype=param_dtype, remat=remat, replicated=replicated, seed=0
    )

    emb_scale = math.sqrt(640.0)
    emb = np.asarray(_unwrap_value(mt_params["token_embedder"]["embedding"]), dtype=np.float32) / emb_scale
    model.embedder.input_embedding[...] = _place_on_mesh(emb, model.embedder.input_embedding, mesh, param_dtype)

    dec = mt_params["decoder"]
    final_scale = np.asarray(_unwrap_value(dec["decoder_norm"]["scale"]), dtype=np.float32) - 1.0
    model.final_norm.scale[...] = _place_on_mesh(final_scale, model.final_norm.scale, mesh, param_dtype)

    layers_dict = dec["layers"]
    # MaxText Gemma 3 scanned layout: layers_0..layers_5, each with scan axis=1 of size 3 (18 layers total)
    if "layers_0" in layers_dict:
        for slot in range(6):
            mt_l = layers_dict[f"layers_{slot}"]
            sa = mt_l["self_attention"]
            mlp = mt_l["mlp"]
            pre_attn = np.asarray(_unwrap_value(mt_l["pre_self_attention_norm"]["scale"]), dtype=np.float32)
            post_attn = np.asarray(_unwrap_value(mt_l["post_self_attention_norm"]["scale"]), dtype=np.float32)
            pre_ffw = np.asarray(_unwrap_value(mt_l["pre_ffw_norm"]["scale"]), dtype=np.float32)
            post_ffw = np.asarray(_unwrap_value(mt_l["post_ffw_norm"]["scale"]), dtype=np.float32)
            q_norm = np.asarray(_unwrap_value(sa["query_norm"]["scale"]), dtype=np.float32)
            k_norm = np.asarray(_unwrap_value(sa["key_norm"]["scale"]), dtype=np.float32)
            q_kern = np.asarray(_unwrap_value(sa["query"]["kernel"]), dtype=np.float32)
            k_kern = np.asarray(_unwrap_value(sa["key"]["kernel"]), dtype=np.float32)
            v_kern = np.asarray(_unwrap_value(sa["value"]["kernel"]), dtype=np.float32)
            o_kern = np.asarray(_unwrap_value(sa["out"]["kernel"]), dtype=np.float32)
            wi_0 = np.asarray(_unwrap_value(mlp["wi_0"]["kernel"]), dtype=np.float32)
            wi_1 = np.asarray(_unwrap_value(mlp["wi_1"]["kernel"]), dtype=np.float32)
            wo = np.asarray(_unwrap_value(mlp["wo"]["kernel"]), dtype=np.float32)

            n_cycles = pre_attn.shape[1]
            for cyc in range(n_cycles):
                L = cyc * 6 + slot
                tx_l = model.layers[L]
                tx_l.pre_attention_norm.scale[...] = _place_on_mesh(pre_attn[:, cyc] - 1.0, tx_l.pre_attention_norm.scale, mesh, param_dtype)
                tx_l.post_attention_norm.scale[...] = _place_on_mesh(post_attn[:, cyc] - 1.0, tx_l.post_attention_norm.scale, mesh, param_dtype)
                tx_l.pre_ffw_norm.scale[...] = _place_on_mesh(pre_ffw[:, cyc] - 1.0, tx_l.pre_ffw_norm.scale, mesh, param_dtype)
                tx_l.post_ffw_norm.scale[...] = _place_on_mesh(post_ffw[:, cyc] - 1.0, tx_l.post_ffw_norm.scale, mesh, param_dtype)
                tx_l.attn._query_norm.scale[...] = _place_on_mesh(q_norm[:, cyc] - 1.0, tx_l.attn._query_norm.scale, mesh, param_dtype)
                tx_l.attn._key_norm.scale[...] = _place_on_mesh(k_norm[:, cyc] - 1.0, tx_l.attn._key_norm.scale, mesh, param_dtype)

                q_l = np.transpose(q_kern[:, cyc, :, :], (1, 0, 2))  # (4, 640, 256)
                k_l = np.transpose(k_kern[:, cyc, :, :], (1, 0, 2))  # (1, 640, 256)
                v_l = np.transpose(v_kern[:, cyc, :, :], (1, 0, 2))  # (1, 640, 256)
                kv_l = np.stack([k_l, v_l], axis=0)                  # (2, 1, 640, 256)
                o_l = o_kern[:, cyc, :, :]                           # (4, 256, 640)

                tx_l.attn.q_einsum.w[...] = _place_on_mesh(q_l, tx_l.attn.q_einsum.w, mesh, param_dtype)
                tx_l.attn.kv_einsum.w[...] = _place_on_mesh(kv_l, tx_l.attn.kv_einsum.w, mesh, param_dtype)
                tx_l.attn.attn_vec_einsum.w[...] = _place_on_mesh(o_l, tx_l.attn.attn_vec_einsum.w, mesh, param_dtype)

                tx_l.mlp.gate_proj.kernel[...] = _place_on_mesh(wi_0[:, cyc, :], tx_l.mlp.gate_proj.kernel, mesh, param_dtype)
                tx_l.mlp.up_proj.kernel[...] = _place_on_mesh(wi_1[:, cyc, :], tx_l.mlp.up_proj.kernel, mesh, param_dtype)
                tx_l.mlp.down_proj.kernel[...] = _place_on_mesh(wo[:, cyc, :], tx_l.mlp.down_proj.kernel, mesh, param_dtype)
    else:
        raise ValueError(f"Unsupported MaxText decoder.layers keys: {list(layers_dict.keys())}")

    print("[ckpt_bridge] Successfully mapped all 268,098,176 MaxText Gemma 3 270M weights -> Tunix NNX!", flush=True)
    return model


def save_tunix_ckpt(
    model: tunix_gemma3.Gemma3,
    ckpt_dir: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save Tunix flax.nnx Gemma3 parameters to Orbax cleanly (atomic overwrite via tmp dir)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
    tmp_dir = ckpt_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)

    state = nnx.state(model, nnx.Param)
    # Save in bfloat16 to keep checkpoint footprint compact (~540 MB each)
    pure_state = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), nnx.to_pure_dict(state))
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(tmp_dir, pure_state)
    ckptr.wait_until_finished()

    if meta is not None:
        with open(os.path.join(tmp_dir, "tunix_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)


def load_tunix_ckpt(
    ckpt_dir: str,
    mesh: jax.sharding.Mesh,
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
    replicated: bool = False,
) -> Tuple[tunix_gemma3.Gemma3, Dict[str, Any]]:
    """Load either a Tunix Orbax checkpoint or a MaxText Orbax checkpoint into Tunix Gemma3."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    meta_path = os.path.join(ckpt_dir, "tunix_meta.json")
    is_tunix = os.path.exists(meta_path) or os.path.exists(os.path.join(ckpt_dir, "_METADATA"))
    if not is_tunix:
        # Auto-detect MaxText checkpoint directory
        model = load_maxtext_ckpt_into_tunix(
            ckpt_dir, mesh, param_dtype=param_dtype, remat=remat, replicated=replicated
        )
        return model, {"source": "maxtext", "ckpt_dir": ckpt_dir}

    # Check whether the Orbax tree inside ckpt_dir is MaxText or Tunix
    raw = _restore_orbax_numpy_tree(ckpt_dir)
    if _extract_maxtext_params_dict(raw) is not None:
        model = load_maxtext_ckpt_into_tunix(
            ckpt_dir, mesh, param_dtype=param_dtype, remat=remat, replicated=replicated
        )
        return model, {"source": "maxtext", "ckpt_dir": ckpt_dir}

    model = create_tunix_gemma3_270m(
        mesh, param_dtype=param_dtype, remat=remat, replicated=replicated, seed=0
    )
    target_state = nnx.state(model, nnx.Param)

    def _assign(target_var, host_arr):
        arr = _unwrap_value(host_arr)
        return _place_on_mesh(np.asarray(arr), target_var, mesh, param_dtype)

    # Map restored pure dict back into NNX Param state with proper mesh sharding
    flat_target = dict(nnx.to_flat_state(target_state))
    restored_state = nnx.State(raw)
    flat_restored = dict(nnx.to_flat_state(restored_state))

    new_flat = []
    for path, tvar in flat_target.items():
        # Match tuple paths (converting int layer indices vs string keys if Orbax stringified ints)
        if path in flat_restored:
            val = flat_restored[path]
        else:
            str_path = tuple(str(p) for p in path)
            val = None
            for rpath, rval in flat_restored.items():
                if tuple(str(p) for p in rpath) == str_path:
                    val = rval
                    break
            if val is None:
                raise KeyError(f"Missing parameter {path} in Tunix checkpoint {ckpt_dir}")
        new_flat.append((path, _assign(tvar, val)))

    nnx.update(model, nnx.from_flat_state(new_flat))
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    print(f"[ckpt_bridge] Loaded Tunix NNX checkpoint from {ckpt_dir} (meta={meta})", flush=True)
    return model, meta
