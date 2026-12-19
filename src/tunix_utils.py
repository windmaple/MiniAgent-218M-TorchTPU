"""Minimal Tunix Gemma 3 270M helpers: simple 8-chip DP mesh and checkpoint load/save."""
import glob
import json
import os
import shutil
from typing import Any, Dict, Optional, Tuple

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from tunix.models.gemma3 import model as tunix_gemma3
from tunix.models.gemma3 import params_safetensors


def make_dp_mesh() -> jax.sharding.Mesh:
    """Create a simple data-parallel mesh (`fsdp=num_devices, tp=1`) for Tunix models."""
    return jax.make_mesh(
        (jax.device_count(), 1),
        ("fsdp", "tp"),
        axis_types=(AxisType.Auto, AxisType.Auto),
    )


def make_gemma3_270m_cfg(
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
) -> tunix_gemma3.ModelConfig:
    """Tunix Gemma 3 270M config with replicated weights and DP-sharded batch activations."""
    cfg = tunix_gemma3.ModelConfig.gemma3_270m(
        sharding_config=tunix_gemma3.ShardingConfig.get_default_sharding(is_sampling=True)
    )
    cfg.param_dtype = param_dtype
    cfg.remat_config = tunix_gemma3.RematConfig.BLOCK if remat else tunix_gemma3.RematConfig.NONE
    return cfg


def save_tunix_gemma3(
    model: tunix_gemma3.Gemma3,
    ckpt_dir: str,
    meta: Optional[Dict[str, Any]] = None,
) -> None:
    """Save Tunix Gemma 3 parameters to Orbax in BF16 (atomic directory swap)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
    tmp_dir = ckpt_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    pure = jax.tree.map(
        lambda x: jnp.asarray(x, dtype=jnp.bfloat16),
        nnx.to_pure_dict(nnx.state(model, nnx.Param)),
    )
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(tmp_dir, pure)
    ckptr.wait_until_finished()
    if meta is not None:
        with open(os.path.join(tmp_dir, "tunix_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)


def load_tunix_gemma3(
    ckpt_dir: str,
    mesh: jax.sharding.Mesh,
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
) -> Tuple[tunix_gemma3.Gemma3, Dict[str, Any]]:
    """Load Tunix Gemma 3 270M from HF `*.safetensors` or Tunix Orbax onto a DP mesh."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    cfg = make_gemma3_270m_cfg(param_dtype=param_dtype, remat=remat)

    if glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        with jax.set_mesh(mesh):
            model = params_safetensors.create_model_from_safe_tensors(
                ckpt_dir, cfg, mesh=mesh, dtype=param_dtype
            )
        meta_path = os.path.join(ckpt_dir, "maxtext_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"source": "hf_safetensors"}
        print(f"[tunix] Loaded HF safetensors from {ckpt_dir}", flush=True)
        return model, meta

    with jax.set_mesh(mesh):
        model = tunix_gemma3.Gemma3(cfg, rngs=nnx.Rngs(0))
        rep = NamedSharding(mesh, P())
        target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, param_dtype, sharding=rep),
            nnx.to_pure_dict(nnx.state(model, nnx.Param)),
        )
        nnx.update(model, ocp.StandardCheckpointer().restore(ckpt_dir, target))
    meta_path = os.path.join(ckpt_dir, "tunix_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    print(f"[tunix] Loaded Orbax checkpoint from {ckpt_dir} (meta={meta})", flush=True)
    return model, meta
