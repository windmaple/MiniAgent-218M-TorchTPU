#!/usr/bin/env python3
"""Stages 1 & 2: Clean MaxText (flax.nnx) Pretraining & Midtraining for Gemma 3 270M.

Teaching-oriented implementation using:
- MaxText native `flax.nnx` Gemma 3 270M + AdamW + WSD cosine LR schedule
- Simple 8-chip data parallelism (`ici_data_parallelism=8`, zero complex sharding)
- Grain (`grain.MapDataset.mix`) over memory-mapped uint32 token shards (0% synthetic CSP)
- Plain `optax.softmax_cross_entropy_with_integer_labels` (zero chunked/custom-VJP ops)
- Built-in MaxText -> HuggingFace `model.safetensors` export for Tunix handoff
"""
import argparse
import glob
import json
import math
import os
import shutil
import time
from typing import Dict, List, Optional

import grain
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
from maxtext.utils import maxtext_utils, model_creation_utils, train_utils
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


class BinShardSource(grain.sources.RandomAccessDataSource):
    """Grain RandomAccessDataSource reading fixed-length (x, y) chunks from uint32 `.bin` shards."""

    def __init__(self, shard_paths: List[str], seq_len: int):
        self.seq_len = seq_len
        self.mmaps = [np.memmap(p, dtype=np.uint32, mode="r") for p in shard_paths]
        self.counts = [max(0, (len(mm) - 1) // seq_len) for mm in self.mmaps]
        self.offsets = np.cumsum([0] + self.counts)

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        shard_i = int(np.searchsorted(self.offsets, idx, side="right")) - 1
        local_i = idx - int(self.offsets[shard_i])
        start = local_i * self.seq_len
        chunk = np.asarray(self.mmaps[shard_i][start : start + self.seq_len + 1], dtype=np.int32)
        return {"x": chunk[:-1], "y": chunk[1:]}


def build_grain_pretrain_dataset(
    shards_root: str,
    domain_weights: Dict[str, float],
    global_batch_size: int,
    seq_len: int,
    seed: int = 42,
):
    """Build an infinite domain-mixed Grain MapDataset yielding `(global_batch, seq_len)` batches."""
    shards_root = os.path.expanduser(shards_root)
    datasets = []
    weights = []
    for i, (dom, w) in enumerate(domain_weights.items()):
        if w <= 0:
            continue
        files = sorted(glob.glob(os.path.join(shards_root, dom, "train_*.bin")))
        if not files:
            raise FileNotFoundError(f"No train_*.bin shards for domain '{dom}' in {shards_root}")
        ds = grain.MapDataset.source(BinShardSource(files, seq_len)).shuffle(seed=seed + i).repeat()
        datasets.append(ds)
        weights.append(w)
    total_w = sum(weights)
    probs = [w / total_w for w in weights]
    return grain.MapDataset.mix(datasets, weights=probs).batch(global_batch_size, drop_remainder=True)


def parse_weights(s: str) -> Dict[str, float]:
    out = {}
    for part in s.split(","):
        k, v = part.strip().split("=")
        out[k.strip()] = float(v.strip())
    return out


def save_maxtext_orbax_params(model_state: nnx.State, ckpt_dir: str, meta: Optional[dict] = None) -> None:
    """Save MaxText NNX Gemma 3 270M parameters to Orbax in BF16 (atomic swap)."""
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


def load_maxtext_orbax_params(model: nnx.Module, ckpt_dir: str, mesh: jax.sharding.Mesh) -> dict:
    """Restore MaxText NNX parameters from an Orbax checkpoint into `model` (FP32 master weights)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    rep = NamedSharding(mesh, P())
    target = jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32, sharding=rep),
        nnx.to_pure_dict(nnx.state(model, nnx.Param)),
    )
    restored = ocp.StandardCheckpointer().restore(ckpt_dir, target)
    nnx.update(model, restored)
    meta_path = os.path.join(ckpt_dir, "maxtext_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    print(f"[train_maxtext] Loaded MaxText Orbax weights from {ckpt_dir} (meta={meta})", flush=True)
    return meta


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["stage1_base", "stage2_midtrain"])
    parser.add_argument("--shards_root", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/shards"))
    parser.add_argument("--domain_weights", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--init_from", type=str, default="", help="MaxText Orbax checkpoint dir for Stage 2 init")
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--per_device_batch_size", type=int, default=4, help="4 for T=1024 or 2 for T=2048 on 16GB TPU v5e")
    parser.add_argument("--grad_accum", type=int, default=1, help="Optional Optax MultiSteps accumulation")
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

    n_devices = jax.device_count()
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
        f"ici_data_parallelism={n_devices}",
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
    global_batch = args.per_device_batch_size * n_devices
    toks_per_micro = global_batch * args.seq_len
    toks_per_step = toks_per_micro * args.grad_accum
    mt_mesh = maxtext_utils.get_mesh_from_config(config)

    create_fn, abstract_model = model_creation_utils.create_nnx_abstract_model(config, mt_mesh)
    learning_rate_schedule, tx = train_utils.create_training_optimizer(config, abstract_model, mesh=mt_mesh)
    if args.grad_accum > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=args.grad_accum)

    with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
        model = create_fn()
        if args.init_from:
            meta = load_maxtext_orbax_params(model, args.init_from, mt_mesh)
            if args.prev_tokens_seen == 0 and "tokens_seen" in meta:
                args.prev_tokens_seen = int(meta["tokens_seen"])
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

    @nnx.jit
    def train_step(m, o, x, y):
        x = jax.lax.with_sharding_constraint(x, P("data", None))
        y = jax.lax.with_sharding_constraint(y, P("data", None))
        B, T = x.shape
        pos = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T))
        seg = jnp.ones((B, T), dtype=jnp.int32)

        def loss_fn(mdl):
            logits = mdl(
                decoder_input_tokens=x,
                decoder_positions=pos,
                decoder_segment_ids=seg,
                enable_dropout=False,
            )
            return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

        loss, grads = nnx.value_and_grad(loss_fn)(m)
        gn = optax.global_norm(grads)
        o.update(m, grads)
        return loss, gn

    @nnx.jit
    def eval_step(m, x, y):
        x = jax.lax.with_sharding_constraint(x, P("data", None))
        y = jax.lax.with_sharding_constraint(y, P("data", None))
        B, T = x.shape
        pos = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T))
        seg = jnp.ones((B, T), dtype=jnp.int32)
        logits = m(
            decoder_input_tokens=x,
            decoder_positions=pos,
            decoder_segment_ids=seg,
            enable_dropout=False,
        )
        return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

    weights = parse_weights(args.domain_weights)
    assert "synthetic_csp" not in weights, "Strict 0% CSP rule violated!"
    train_ds = build_grain_pretrain_dataset(
        args.shards_root, weights, global_batch, args.seq_len, seed=args.seed
    )
    train_iter = iter(train_ds)
    eval_domains = [
        d for d in weights
        if os.path.exists(os.path.join(os.path.expanduser(args.shards_root), d, "val.bin"))
    ]

    def run_val_eval(max_batches: int = 8) -> Dict[str, float]:
        res = {}
        with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
            for dom in eval_domains:
                val_path = os.path.join(os.path.expanduser(args.shards_root), dom, "val.bin")
                val_ds = grain.MapDataset.source(BinShardSource([val_path], args.seq_len)).batch(
                    global_batch, drop_remainder=True
                )
                ce_sum, n_b = 0.0, 0
                for batch in val_ds:
                    if n_b >= max_batches:
                        break
                    ce_sum += float(eval_step(model, batch["x"], batch["y"]))
                    n_b += 1
                if n_b > 0:
                    mean_ce = ce_sum / n_b
                    res[dom] = round(mean_ce, 4)
                    res[f"{dom}_ppl"] = round(math.exp(min(20.0, mean_ce)), 2)
        return res

    peak_bf16_flops = get_peak_bf16_flops(n_devices)
    flops_per_tok = estimate_flops_per_token(args.seq_len)
    print(
        f"=== MaxText {args.stage} (Grain + plain DP) | chips={n_devices} | "
        f"params={GEMMA3_270M_TOTAL_PARAMS/1e6:.2f}M (non_emb={GEMMA3_270M_NON_EMB_PARAMS/1e6:.2f}M) | "
        f"B_dev={args.per_device_batch_size} GA={args.grad_accum} T={args.seq_len} ({toks_per_step:,} tok/step) | "
        f"lr={args.learning_rate} sched={args.lr_schedule_type} steps={args.steps} max_hours={args.max_hours} ===",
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
                config={**vars(args), "n_devices": n_devices, "toks_per_step": toks_per_step},
            )
            print(f"[W&B] Tracking run: {wb_run.url}", flush=True)
        except Exception as e:
            print(f"[W&B] Init warning: {e}", flush=True)

    tokens_seen = args.prev_tokens_seen
    t_start = time.time()
    t_interval = t_start
    interval_steps = 0
    last_step = 0

    with jax.set_mesh(mt_mesh), logical_axis_rules(config.logical_axis_rules):
        for step in range(args.steps):
            for _ in range(args.grad_accum):
                batch = next(train_iter)
                loss, gn = train_step(model, optimizer, batch["x"], batch["y"])

            tokens_seen += toks_per_step
            interval_steps += 1
            last_step = step + 1

            if step == 0:
                jax.block_until_ready(loss)
                print(
                    f"[{args.stage}] Step 1 compiled & finished in {time.time()-t_start:.1f}s "
                    f"(loss={float(loss):.4f})",
                    flush=True,
                )
                t_interval = time.time()
                interval_steps = 0

            if (step + 1) % args.log_every == 0 or step == 0:
                loss_val = float(loss)
                gn_val = float(gn)
                lr_val = float(learning_rate_schedule(step))
                now = time.time()
                dt = max(1e-3, now - t_interval)
                tok_s = (interval_steps * toks_per_step) / dt if interval_steps > 0 else 0.0
                elapsed_h = (now - t_start) / 3600.0
                mfu = (flops_per_tok * tok_s) / peak_bf16_flops * 100.0 if tok_s > 0 else 0.0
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
                    **tpu_tel,
                }
                print(
                    f"[{args.stage}] step={step+1:5d}/{args.steps} | tok={tokens_seen/1e9:5.3f}B | "
                    f"loss={loss_val:.4f} | gn={gn_val:.2f} | lr={lr_val:.2e} | "
                    f"{tok_s/1e3:6.1f}k tok/s ({mfu:4.1f}% MFU) | elapsed={elapsed_h:.2f}h",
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
                    print(f"[{args.stage}] Reached max_hours={args.max_hours:.2f}h at step {step+1}. Stopping.", flush=True)
                    break

            if (step + 1) % args.eval_every == 0:
                val_metrics = run_val_eval(max_batches=8)
                print(f"[{args.stage} EVAL] step={step+1} | {val_metrics}", flush=True)
                with open(log_file, "a") as lf:
                    lf.write(json.dumps({"stage": args.stage, "event": "eval", "step": step + 1, **val_metrics}) + "\n")
                if wb_run is not None:
                    wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=step + 1)
                t_interval = time.time()
                interval_steps = 0

            if (step + 1) % args.save_every == 0:
                save_maxtext_orbax_params(
                    nnx.state(model, nnx.Param),
                    os.path.join(out_dir, "latest"),
                    meta={"stage": args.stage, "step": step + 1, "tokens_seen": tokens_seen},
                )
                t_interval = time.time()
                interval_steps = 0

    val_metrics = run_val_eval(max_batches=16)
    elapsed_total_h = (time.time() - t_start) / 3600.0
    print(f"[{args.stage} FINAL EVAL] step={last_step} | {val_metrics}", flush=True)
    with open(log_file, "a") as lf:
        lf.write(json.dumps({
            "stage": args.stage,
            "event": "final_eval",
            "step": last_step,
            "tokens_seen_B": round(tokens_seen / 1e9, 4),
            "elapsed_h": round(elapsed_total_h, 3),
            **val_metrics,
        }) + "\n")

    final_ckpt = os.path.join(out_dir, "final")
    final_params = nnx.state(model, nnx.Param)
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
    latest_dir = os.path.join(out_dir, "latest")
    if os.path.exists(latest_dir):
        shutil.rmtree(latest_dir, ignore_errors=True)
    print(f"[{args.stage}] COMPLETE! ({tokens_seen/1e9:.3f}B tokens, {elapsed_total_h:.2f}h) -> {final_ckpt}", flush=True)

    if wb_run is not None:
        try:
            wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=last_step)
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning: {e}", flush=True)


if __name__ == "__main__":
    main()
