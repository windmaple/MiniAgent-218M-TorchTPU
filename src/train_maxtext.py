#!/usr/bin/env python3
"""Stages 1 & 2: Native MaxText (flax.nnx) Pre-training & Mid-training for Gemma 3 270M.

Uses MaxText 0.2.7 (`pyconfig`, `model_creation_utils.create_nnx_abstract_model`,
`maxtext.optimizers.get_optimizer` + MaxText WSD cosine LR schedule, built-in HF safetensors export)
with plain `@jax.checkpoint` + `jax.lax.scan` + `optax.softmax_cross_entropy_with_integer_labels`
for simple, memory-efficient 262k-vocab cross-entropy on 8x TPU v5e.

Strictly uses 0% synthetic CSP data in both Stage 1 base pretraining and Stage 2 midtraining
on the exact `"sudoku"`-filtered uint32 shards (`fineweb_edu`, `cosmopedia`, `finemath`, `code`).
"""
import argparse
import functools
import glob
import json
import math
import os
import shutil
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from flax.core.spmd import logical_axis_rules
from jax.sharding import NamedSharding, PartitionSpec as P
from maxtext.checkpoint_conversion.utils.hf_model_configs import HF_MODEL_CONFIGS
from maxtext.checkpoint_conversion.utils.hf_shape import GEMMA3_HF_WEIGHTS_TO_SHAPE
from maxtext.checkpoint_conversion.utils.param_mapping import (
    GEMMA3_MAXTEXT_TO_HF_PARAM_HOOK_FN,
    GEMMA3_MAXTEXT_TO_HF_PARAM_MAPPING,
)
from maxtext.checkpoint_conversion.utils.utils import process_maxtext_param
from maxtext.utils import max_utils, maxtext_utils, model_creation_utils, train_utils
from safetensors.flax import save_file as save_safetensors

try:
    import wandb
except ImportError:
    wandb = None

from gemma3_maxtext_cfg import (
    GEMMA3_270M_NON_EMB_PARAMS,
    GEMMA3_270M_TOTAL_PARAMS,
    build_maxtext_gemma3_270m_config,
    estimate_flops_per_token,
    get_peak_bf16_flops,
    query_tpu_telemetry,
)


class DomainShardMaxTextLoader:
    """Zero-copy uint32 memory-mapped shard loader with domain-weighted sampling."""

    def __init__(
        self,
        shards_root: str,
        domain_weights: Dict[str, float],
        global_batch_size: int,
        seq_len: int,
        seed: int = 42,
    ):
        self.shards_root = os.path.expanduser(shards_root)
        self.global_batch_size = global_batch_size
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.domains: List[str] = []
        self.probs: List[float] = []
        self.shards: Dict[str, List[str]] = {}
        self.mmaps: Dict[str, np.memmap] = {}
        self.shard_idx: Dict[str, int] = {}
        self.pos: Dict[str, int] = {}

        total_w = 0.0
        for dom, w in domain_weights.items():
            if w <= 0:
                continue
            files = sorted(glob.glob(os.path.join(self.shards_root, dom, "train_*.bin")))
            if not files:
                raise FileNotFoundError(f"No train_*.bin shards for domain '{dom}' in {self.shards_root}")
            self.domains.append(dom)
            self.probs.append(w)
            total_w += w
            self.shards[dom] = files
            self.shard_idx[dom] = 0
            self.pos[dom] = 0
            self._open_shard(dom)

        self.probs = [p / total_w for p in self.probs]

    def _open_shard(self, dom: str) -> None:
        path = self.shards[dom][self.shard_idx[dom]]
        self.mmaps[dom] = np.memmap(path, dtype=np.uint32, mode="r")
        if self.pos[dom] + self.seq_len + 1 >= len(self.mmaps[dom]):
            self.pos[dom] = 0

    def _sample_seq(self, dom: str) -> Tuple[np.ndarray, np.ndarray]:
        mm = self.mmaps[dom]
        p = self.pos[dom]
        need = self.seq_len + 1
        if p + need > len(mm):
            self.shard_idx[dom] = (self.shard_idx[dom] + 1) % len(self.shards[dom])
            self.pos[dom] = int(self.rng.integers(0, min(4096, max(1, self.seq_len))))
            self._open_shard(dom)
            mm = self.mmaps[dom]
            p = self.pos[dom]
        chunk = mm[p : p + need].astype(np.int32)
        self.pos[dom] = p + self.seq_len
        return chunk[:-1], chunk[1:]

    def next_batch(self) -> Tuple[np.ndarray, np.ndarray]:
        dom_choices = self.rng.choice(len(self.domains), size=self.global_batch_size, p=self.probs)
        xs = np.empty((self.global_batch_size, self.seq_len), dtype=np.int32)
        ys = np.empty((self.global_batch_size, self.seq_len), dtype=np.int32)
        for i, d_idx in enumerate(dom_choices):
            x, y = self._sample_seq(self.domains[d_idx])
            xs[i] = x
            ys[i] = y
        return xs, ys


def parse_weights(s: str) -> Dict[str, float]:
    out = {}
    for part in s.split(","):
        k, v = part.strip().split("=")
        out[k.strip()] = float(v.strip())
    return out


def save_maxtext_orbax_params(model_state: nnx.State, ckpt_dir: str, meta: Optional[dict] = None) -> None:
    """Save MaxText NNX Gemma 3 270M parameters cleanly to Orbax (compact BF16, atomic overwrite)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
    tmp_dir = ckpt_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    pure = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), nnx.to_pure_dict(model_state))
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(tmp_dir, pure)
    ckptr.wait_until_finished()
    if meta is not None:
        with open(os.path.join(tmp_dir, "maxtext_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)


def export_maxtext_to_hf_safetensors(model_state: nnx.State, config, out_dir: str) -> str:
    """Export MaxText NNX Gemma 3 270M weights to standard HF `model.safetensors` + `config.json`."""
    hf_cfg = HF_MODEL_CONFIGS["gemma3-4b"].to_dict()
    hf_cfg["text_config"].update({
        "hidden_size": 640,
        "intermediate_size": 2048,
        "num_hidden_layers": 18,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "vocab_size": 262144,
        "sliding_window": 512,
        "rope_local_base_freq": 10000.0,
        "rope_theta": 1000000.0,
        "query_pre_attn_scalar": 256,
        "rms_norm_eps": 1e-6,
    })
    hf_cfg["vision_config"]["num_hidden_layers"] = 0

    pmap = GEMMA3_MAXTEXT_TO_HF_PARAM_MAPPING(hf_cfg, config, scan_layers=True)
    hooks = GEMMA3_MAXTEXT_TO_HF_PARAM_HOOK_FN(hf_cfg, config, scan_layers=True, saving_to_hf=True)
    shapes = GEMMA3_HF_WEIGHTS_TO_SHAPE(hf_cfg)

    def _flatten(d, prefix="params"):
        out = {}
        for k, v in d.items():
            nk = f"{prefix}-{k}"
            if isinstance(v, dict):
                if set(v.keys()) == {"value"}:
                    out[nk] = jax.device_get(v["value"])
                else:
                    out.update(_flatten(v, nk))
            else:
                out[nk] = jax.device_get(v)
        return out

    hf_tensors = {}
    for k, w in _flatten(nnx.to_pure_dict(model_state)).items():
        for hf_k, hf_w in process_maxtext_param(k, w, pmap, hooks, shapes, config):
            # Text-only Gemma3ForCausalLM key format (matches google/gemma-3-270m & Tunix)
            hf_tensors[hf_k.replace("model.language_model.", "model.")] = jnp.asarray(hf_w, dtype=jnp.bfloat16)

    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "model.safetensors")
    save_safetensors(hf_tensors, st_path)
    text_cfg = dict(hf_cfg["text_config"])
    text_cfg["architectures"] = ["Gemma3ForCausalLM"]
    text_cfg["model_type"] = "gemma3_text"
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(text_cfg, f, indent=2)
    print(f"[train_maxtext] Exported {len(hf_tensors)} HF tensors -> {st_path}", flush=True)
    return st_path


def load_maxtext_orbax_params(model: nnx.Module, ckpt_dir: str, mesh: jax.sharding.Mesh) -> dict:
    """Restore MaxText NNX parameters from an Orbax checkpoint into `model` (FP32 master weights)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    ckptr = ocp.StandardCheckpointer()
    raw = ckptr.restore(ckpt_dir)
    rep_shd = NamedSharding(mesh, P())
    target_state = nnx.state(model, nnx.Param)
    flat_target = dict(nnx.to_flat_state(target_state))
    flat_restored = dict(nnx.to_flat_state(nnx.State(raw)))

    new_flat = []
    for path, tvar in flat_target.items():
        if path in flat_restored:
            val = flat_restored[path]
        else:
            sp = tuple(str(p) for p in path)
            val = next(rv for rp, rv in flat_restored.items() if tuple(str(p) for p in rp) == sp)
        if isinstance(val, dict) and set(val.keys()) == {"value"}:
            val = val["value"]
        arr = jax.device_put(jnp.asarray(np.asarray(val, dtype=np.float32), dtype=jnp.float32), rep_shd)
        new_flat.append((path, arr))
    nnx.update(model, nnx.from_flat_state(new_flat))
    meta_path = os.path.join(ckpt_dir, "maxtext_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    print(f"[train_maxtext] Loaded MaxText Orbax weights from {ckpt_dir} (meta={meta})", flush=True)
    return meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["stage1_base", "stage2_midtrain"])
    parser.add_argument("--shards_root", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/shards"))
    parser.add_argument("--domain_weights", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--init_from", type=str, default="", help="MaxText Orbax checkpoint dir for Stage 2 init")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--per_device_batch_size", type=int, default=32)
    parser.add_argument("--remat_policy", type=str, default="full")
    parser.add_argument("--attention", type=str, default="flash")
    parser.add_argument("--learning_rate", type=float, default=1.0e-3)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--adam_b1", type=float, default=0.9)
    parser.add_argument("--adam_b2", type=float, default=0.95)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--z_loss_multiplier", type=float, default=1e-4)
    parser.add_argument("--steps", type=int, default=29500)
    parser.add_argument("--warmup_steps_fraction", type=float, default=0.02)
    parser.add_argument("--lr_schedule_type", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--wsd_decay_steps_fraction", type=float, default=0.0)
    parser.add_argument("--wsd_decay_style", type=str, default="cosine")
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--save_every", type=int, default=2500)
    parser.add_argument("--max_hours", type=float, default=7.5)
    parser.add_argument("--prev_tokens_seen", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-maxtext-tunix")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-maxtext-tunix-v5e8")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/wandb"))
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    log_file = os.path.abspath(os.path.expanduser(args.log_file))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    overrides = [
        f"base_output_directory={out_dir}",
        f"run_name={args.stage}",
        "dataset_type=synthetic",
        "enable_checkpointing=false",
        "enable_tensorboard=false",
        "eval_interval=0",
        f"steps={args.steps}",
        f"max_target_length={args.seq_len}",
        f"per_device_batch_size={args.per_device_batch_size}",
        "gradient_accumulation_steps=1",
        f"remat_policy={args.remat_policy}",
        f"attention={args.attention}",
        "dtype=bfloat16",
        "weight_dtype=float32",
        "ici_data_parallelism=8",
        "ici_fsdp_parallelism=1",
        "ici_tensor_parallelism=1",
        "opt_type=adamw",
        f"learning_rate={args.learning_rate}",
        f"adam_weight_decay={args.weight_decay}",
        f"adam_b1={args.adam_b1}",
        f"adam_b2={args.adam_b2}",
        f"gradient_clipping_threshold={args.grad_clip}",
        f"z_loss_multiplier={args.z_loss_multiplier}",
        f"lr_schedule_type={args.lr_schedule_type}",
        f"warmup_steps_fraction={args.warmup_steps_fraction}",
        f"learning_rate_final_fraction={args.min_lr_ratio}",
        f"wsd_decay_steps_fraction={args.wsd_decay_steps_fraction}",
        f"wsd_decay_style={args.wsd_decay_style}",
        f"init_weights_seed={args.seed}",
        f"data_shuffle_seed={args.seed}",
    ]
    config = build_maxtext_gemma3_270m_config(overrides)
    n_devices = jax.device_count()
    global_batch = args.per_device_batch_size * n_devices
    toks_per_step = global_batch * args.seq_len
    mt_mesh = maxtext_utils.get_mesh_from_config(config)

    # Instantiate MaxText NNX Gemma 3 270M + MaxText's exact LR schedule & AdamW optimizer
    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(config, mt_mesh)
    learning_rate_schedule, tx = train_utils.create_training_optimizer(config, abstract_model, mesh=mt_mesh)

    with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
        model = create_fn()
        if args.init_from:
            meta = load_maxtext_orbax_params(model, args.init_from, mt_mesh)
            if args.prev_tokens_seen == 0 and "tokens_seen" in meta:
                args.prev_tokens_seen = int(meta["tokens_seen"])
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    gdef, state = nnx.split((model, optimizer))
    dshd = NamedSharding(mt_mesh, P("data", None))

    ce_chunks = max(8, args.seq_len // 128)

    def chunked_ce(h, w, y, chunks: int = ce_chunks):
        B, T, D = h.shape
        hc = h.reshape(B, chunks, T // chunks, D).transpose(1, 0, 2, 3)
        yc = y.reshape(B, chunks, T // chunks).transpose(1, 0, 2)

        @jax.checkpoint
        def _step(acc, inp):
            hi, yi = inp
            logits = jnp.einsum("btd,vd->btv", hi, w, preferred_element_type=jnp.float32)
            return acc + jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, yi)), None

        tot, _ = jax.lax.scan(_step, jnp.float32(0.0), (hc, yc))
        return tot / chunks

    pos_dev = jax.device_put(np.broadcast_to(np.arange(args.seq_len, dtype=np.int32), (global_batch, args.seq_len)).copy(), dshd)
    seg_dev = jax.device_put(np.ones((global_batch, args.seq_len), dtype=np.int32), dshd)
    inv_sqrt_d = jnp.float32(1.0 / math.sqrt(640.0))

    @functools.partial(jax.jit, donate_argnums=(0,))
    def p_train_step(st, x, y, pos, seg):
        m, o = nnx.merge(gdef, st)

        def loss_fn(mdl):
            h = mdl(
                decoder_input_tokens=x,
                decoder_positions=pos,
                decoder_segment_ids=seg,
                enable_dropout=False,
                skip_lm_head=True,
            )
            h = (mdl.decoder.decoder_norm(h) * inv_sqrt_d).astype(jnp.bfloat16)
            w = mdl.token_embedder.embedding[...].astype(jnp.bfloat16)
            return chunked_ce(h, w, y)

        loss, grads = nnx.value_and_grad(loss_fn)(m)
        gn = optax.global_norm(grads)
        o.update(m, grads)
        return nnx.state((m, o)), loss, gn

    @jax.jit
    def p_eval_step(st, x, y, pos, seg):
        m, _ = nnx.merge(gdef, st)
        h = m(
            decoder_input_tokens=x,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            enable_dropout=False,
            skip_lm_head=True,
        )
        h = (m.decoder.decoder_norm(h) * inv_sqrt_d).astype(jnp.bfloat16)
        w = m.token_embedder.embedding[...].astype(jnp.bfloat16)
        return chunked_ce(h, w, y)

    weights = parse_weights(args.domain_weights)
    assert "synthetic_csp" not in weights, "Strict 0% CSP rule violated!"
    loader = DomainShardMaxTextLoader(args.shards_root, weights, global_batch, args.seq_len, seed=args.seed)
    eval_domains = [d for d in weights.keys() if os.path.exists(os.path.join(os.path.expanduser(args.shards_root), d, "val.bin"))]

    def run_val_eval(cur_state, max_batches: int = 8) -> Dict[str, float]:
        res = {}
        with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
            for dom in eval_domains:
                val_path = os.path.join(os.path.expanduser(args.shards_root), dom, "val.bin")
                mm = np.memmap(val_path, dtype=np.uint32, mode="r")
                n_b = min(max_batches, (len(mm) - 1) // (global_batch * args.seq_len))
                if n_b <= 0:
                    continue
                ce_sum = 0.0
                for b in range(n_b):
                    off = b * global_batch * args.seq_len
                    chunk = mm[off : off + global_batch * args.seq_len + 1].astype(np.int32)
                    xb = jax.device_put(chunk[:-1].reshape(global_batch, args.seq_len), dshd)
                    yb = jax.device_put(chunk[1:].reshape(global_batch, args.seq_len), dshd)
                    ce_sum += float(jax.device_get(p_eval_step(cur_state, xb, yb, pos_dev, seg_dev)))
                mean_ce = ce_sum / n_b
                res[dom] = round(mean_ce, 4)
                res[f"{dom}_ppl"] = round(math.exp(min(20.0, mean_ce)), 2)
        return res

    peak_bf16_flops = get_peak_bf16_flops(n_devices)
    flops_per_tok = estimate_flops_per_token(args.seq_len)
    print(
        f"=== MaxText {args.stage} | chips={n_devices} (peak={peak_bf16_flops/1e12:.0f} TF) | "
        f"params={GEMMA3_270M_TOTAL_PARAMS/1e6:.2f}M (non_emb={GEMMA3_270M_NON_EMB_PARAMS/1e6:.2f}M) | "
        f"B_dev={args.per_device_batch_size} T={args.seq_len} ({toks_per_step:,} tok/step) | "
        f"opt=adamw lr={args.learning_rate} sched={args.lr_schedule_type} decay={args.wsd_decay_steps_fraction} | "
        f"steps=0->{args.steps} | max_hours={args.max_hours} ===",
        flush=True,
    )

    wb_run = None
    if wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        try:
            wb_run = wandb.init(
                project=args.wandb_project,
                group=args.wandb_group,
                name=args.stage,
                dir=args.wandb_dir,
                config={**vars(args), "n_devices": n_devices, "toks_per_step": toks_per_step, "framework": "maxtext-0.2.7"},
            )
            print(f"[W&B] Tracking run: {wb_run.url}", flush=True)
        except Exception as e:
            print(f"[W&B] Init warning: {e}", flush=True)

    tokens_seen = args.prev_tokens_seen
    t_start = time.time()
    t_interval = t_start
    interval_steps = 0
    last_step = 0

    next_x, next_y = loader.next_batch()
    with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
        for step in range(args.steps):
            xb = jax.device_put(next_x, dshd)
            yb = jax.device_put(next_y, dshd)
            state, loss, gn = p_train_step(state, xb, yb, pos_dev, seg_dev)
            if step + 1 < args.steps:
                next_x, next_y = loader.next_batch()

            tokens_seen += toks_per_step
            interval_steps += 1
            last_step = step + 1

            if step == 0:
                jax.block_until_ready(loss)
                print(
                    f"[{args.stage}] Step 1 compiled & finished in {time.time()-t_start:.1f}s "
                    f"(loss={float(jax.device_get(loss)):.4f})",
                    flush=True,
                )
                t_interval = time.time()
                interval_steps = 0

            if (step + 1) % args.log_every == 0 or step == 0:
                loss_val = float(jax.device_get(loss))
                gn_val = float(jax.device_get(gn))
                lr_val = float(learning_rate_schedule(step))
                now = time.time()
                dt = max(1e-3, now - t_interval)
                tok_s = (interval_steps * toks_per_step) / dt if interval_steps > 0 else 0.0
                elapsed_h = (now - t_start) / 3600.0
                mfu = (flops_per_tok * tok_s) / peak_bf16_flops * 100.0 if tok_s > 0 else 0.0
                rem_steps = args.steps - (step + 1)
                eta_h = (rem_steps * toks_per_step / max(1.0, tok_s)) / 3600.0 if tok_s > 0 else 0.0
                tpu_tel = query_tpu_telemetry() if ((step + 1) % (args.log_every * 4) == 0 or step == 0) else {}
                rec = {
                    "stage": args.stage,
                    "step": step + 1,
                    "tokens_seen_B": round(tokens_seen / 1e9, 4),
                    "loss": round(loss_val, 4),
                    "grad_norm": round(gn_val, 3),
                    "lr": round(lr_val, 7),
                    "tok_per_sec": round(tok_s, 1),
                    "mfu_pct": round(mfu, 1),
                    "elapsed_h": round(elapsed_h, 3),
                    "eta_h": round(eta_h, 2),
                    **tpu_tel,
                }
                hbm_msg = (
                    f" | HBM={tpu_tel['tpu/hbm_used_gib']:.2f}/{tpu_tel['tpu/hbm_total_gib']:.2f}GiB "
                    f"({tpu_tel['tpu/hbm_util_pct']:.1f}%) duty={tpu_tel['tpu/duty_cycle_pct']:.1f}%"
                    if "tpu/hbm_used_gib" in tpu_tel else ""
                )
                print(
                    f"[{args.stage}] step={step+1:5d}/{args.steps} | tok={tokens_seen/1e9:5.3f}B | "
                    f"loss={loss_val:.4f} | gn={gn_val:.2f} | lr={lr_val:.2e} | "
                    f"{tok_s/1e3:6.1f}k tok/s ({mfu:4.1f}% MFU){hbm_msg} | elapsed={elapsed_h:.2f}h | eta={eta_h:.2f}h",
                    flush=True,
                )
                with open(log_file, "a") as lf:
                    lf.write(json.dumps(rec) + "\n")
                if wb_run is not None:
                    wb_run.log(
                        {
                            "train/loss": loss_val,
                            "train/grad_norm": gn_val,
                            "train/lr": lr_val,
                            "train/tokens_seen_B": tokens_seen / 1e9,
                            "perf/tok_per_sec": tok_s,
                            "perf/mfu_pct": mfu,
                            **tpu_tel,
                        },
                        step=step + 1,
                    )
                if step != 0:
                    t_interval = time.time()
                    interval_steps = 0

                if elapsed_h >= args.max_hours:
                    print(f"[{args.stage}] Reached max_hours={args.max_hours:.2f}h at step {step+1}. Stopping cleanly.", flush=True)
                    break

            if (step + 1) % args.eval_every == 0:
                val_metrics = run_val_eval(state, max_batches=8)
                val_rec = {"stage": args.stage, "event": "eval", "step": step + 1, "tokens_seen_B": round(tokens_seen / 1e9, 4), **val_metrics}
                print(f"[{args.stage} EVAL] step={step+1} | {val_metrics}", flush=True)
                with open(log_file, "a") as lf:
                    lf.write(json.dumps(val_rec) + "\n")
                if wb_run is not None:
                    wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=step + 1)
                t_interval = time.time()
                interval_steps = 0

            if (step + 1) % args.save_every == 0:
                m_cur, _ = nnx.merge(gdef, state)
                save_maxtext_orbax_params(
                    nnx.state(m_cur, nnx.Param),
                    os.path.join(out_dir, "latest"),
                    meta={"stage": args.stage, "step": step + 1, "tokens_seen": tokens_seen},
                )
                print(f"[{args.stage}] Saved Orbax checkpoint latest/ at step {step+1}", flush=True)
                t_interval = time.time()
                interval_steps = 0

    val_metrics = run_val_eval(state, max_batches=16)
    elapsed_total_h = (time.time() - t_start) / 3600.0
    final_rec = {
        "stage": args.stage,
        "event": "final_eval",
        "step": last_step,
        "tokens_seen_B": round(tokens_seen / 1e9, 4),
        "elapsed_h": round(elapsed_total_h, 3),
        **val_metrics,
    }
    print(f"[{args.stage} FINAL EVAL] step={last_step} | {val_metrics}", flush=True)
    with open(log_file, "a") as lf:
        lf.write(json.dumps(final_rec) + "\n")

    m_final, _ = nnx.merge(gdef, state)
    final_ckpt = os.path.join(out_dir, "final")
    final_params = nnx.state(m_final, nnx.Param)
    save_maxtext_orbax_params(
        final_params,
        final_ckpt,
        meta={
            "stage": args.stage,
            "step": last_step,
            "tokens_seen": tokens_seen,
            "tokens_seen_B": round(tokens_seen / 1e9, 4),
            "elapsed_h": round(elapsed_total_h, 3),
            "val_metrics": val_metrics,
        },
    )
    export_maxtext_to_hf_safetensors(final_params, config, final_ckpt)
    # Remove intermediate latest/ to save disk space once final/ is safely saved
    latest_dir = os.path.join(out_dir, "latest")
    if os.path.exists(latest_dir):
        shutil.rmtree(latest_dir, ignore_errors=True)
    print(f"[{args.stage}] COMPLETE! ({tokens_seen/1e9:.3f}B tokens, {elapsed_total_h:.2f}h) -> {final_ckpt}", flush=True)

    if wb_run is not None:
        try:
            wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=last_step)
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
