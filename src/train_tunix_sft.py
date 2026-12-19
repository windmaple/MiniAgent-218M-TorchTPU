#!/usr/bin/env python3
"""Stage 3: Clean Tunix (flax.nnx) SFT on 7 Non-Sudoku CSP Environments (8x TPU v5e).

Teaching-oriented implementation using:
- Tunix `Gemma3(ModelConfig.gemma3_270m())` loaded from Stage 2 HF `model.safetensors`
- Simple 8-chip data parallelism (`jax.make_mesh((8, 1), ("fsdp", "tp"))`)
- Grain (`grain.MapDataset`) over packed 2048-token assistant-masked SFT arrays
- Native Tunix `PeftTrainer.train(train_ds, eval_ds)` with plain unchunked Optax CE loss
"""
import argparse
import glob
import json
import os
import shutil
import time
from typing import Any, Dict

import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from tunix.models.gemma3 import model as tunix_gemma3
from tunix.models.gemma3 import params_safetensors
from tunix.sft import peft_trainer
from tunix.sft import utils as tunix_sft_utils


def load_tunix_gemma3(ckpt_dir: str, mesh: jax.sharding.Mesh) -> tunix_gemma3.Gemma3:
    """Load Tunix Gemma 3 270M (FP32, block remat) from HF `*.safetensors` or Orbax."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    cfg = tunix_gemma3.ModelConfig.gemma3_270m(
        sharding_config=tunix_gemma3.ShardingConfig.get_default_sharding(is_sampling=True)
    )
    cfg.param_dtype = jnp.float32
    cfg.remat_config = tunix_gemma3.RematConfig.BLOCK
    if glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        with jax.set_mesh(mesh):
            model = params_safetensors.create_model_from_safe_tensors(
                ckpt_dir, cfg, mesh=mesh, dtype=jnp.float32
            )
        print(f"[tunix] Loaded HF safetensors from {ckpt_dir}", flush=True)
        return model
    with jax.set_mesh(mesh):
        model = tunix_gemma3.Gemma3(cfg, rngs=nnx.Rngs(0))
        rep = NamedSharding(mesh, P())
        target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, jnp.float32, sharding=rep),
            nnx.to_pure_dict(nnx.state(model, nnx.Param)),
        )
        nnx.update(model, ocp.StandardCheckpointer().restore(ckpt_dir, target))
    print(f"[tunix] Loaded Orbax checkpoint from {ckpt_dir}", flush=True)
    return model


def save_tunix_gemma3(model: tunix_gemma3.Gemma3, ckpt_dir: str, meta: Dict[str, Any]) -> None:
    """Save Tunix Gemma 3 parameters to Orbax in BF16 (atomic swap)."""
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
    with open(os.path.join(tmp_dir, "tunix_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)


class SftArraySource(grain.sources.RandomAccessDataSource):
    """Grain RandomAccessDataSource wrapping packed `(x, y)` int32 SFT `.npy` arrays."""

    def __init__(self, x_arr: np.ndarray, y_arr: np.ndarray):
        self.x = x_arr
        self.y = y_arr

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        return {
            "x": np.asarray(self.x[idx], dtype=np.int32),
            "y": np.asarray(self.y[idx], dtype=np.int32),
        }


def gen_model_input_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a Grain batch `{'x': [B, T], 'y': [B, T]}` into Tunix Gemma 3 inputs."""
    x = batch["x"]
    y = batch["y"]
    B, T = x.shape
    positions = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T))
    attn_mask = tunix_sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
    return {
        "input_tokens": x,
        "target_tokens": y,
        "positions": positions,
        "attention_mask": attn_mask,
    }


def sft_loss_fn(
    model,
    input_tokens: jax.Array,
    target_tokens: jax.Array,
    positions: jax.Array,
    attention_mask: jax.Array,
) -> jax.Array:
    """Plain assistant-masked cross-entropy loss (`y == -100` ignored)."""
    logits, _ = model(input_tokens, positions, None, attention_mask)
    valid = (target_tokens != -100).astype(jnp.float32)
    safe_y = jnp.where(target_tokens != -100, target_tokens, 0)
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, safe_y) * valid
    return jnp.sum(ce) / jnp.maximum(jnp.sum(valid), 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True, help="Stage 2 HF safetensors dir or Tunix Orbax ckpt")
    parser.add_argument("--sft_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/sft"))
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage3_sft"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/logs/stage3_sft.jsonl"))
    parser.add_argument("--per_device_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=7.0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    log_file = os.path.abspath(os.path.expanduser(args.log_file))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    n_devices = jax.device_count()
    mesh = jax.make_mesh((n_devices, 1), ("fsdp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))

    sft_dir = os.path.expanduser(args.sft_dir)
    train_x = np.load(os.path.join(sft_dir, "train_x.npy"), mmap_mode="r")
    train_y = np.load(os.path.join(sft_dir, "train_y.npy"), mmap_mode="r")
    val_x = np.load(os.path.join(sft_dir, "val_x.npy"))
    val_y = np.load(os.path.join(sft_dir, "val_y.npy"))

    n_seqs, seq_len = train_x.shape
    global_micro_batch = args.per_device_batch_size * n_devices
    seqs_per_step = global_micro_batch * args.grad_accum
    toks_per_step = seqs_per_step * seq_len
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    max_steps = args.max_steps if args.max_steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = min(max(1, max_steps - 1), max(20, int(0.05 * max_steps)))

    print(
        f"=== Tunix Stage 3 SFT (PeftTrainer + Grain) | chips={n_devices} | init={args.init_from} | "
        f"n_seqs={n_seqs:,} (len={seq_len}) | B_dev={args.per_device_batch_size} GA={args.grad_accum} "
        f"({toks_per_step:,} tok/step) | steps={max_steps} (~{args.epochs:.1f} epochs) | lr={args.lr} ===",
        flush=True,
    )

    model = load_tunix_gemma3(args.init_from, mesh)

    # Grain datasets for train & validation (no manual shuffling/slicing or device_put!)
    train_ds = (
        grain.MapDataset.source(SftArraySource(train_x, train_y))
        .shuffle(seed=args.seed)
        .repeat()
        .batch(global_micro_batch, drop_remainder=True)
    )
    eval_ds = (
        grain.MapDataset.source(SftArraySource(val_x[: global_micro_batch * 16], val_y[: global_micro_batch * 16]))
        .batch(global_micro_batch, drop_remainder=True)
    )

    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.lr / max(1, warmup_steps),
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=max_steps,
        end_value=args.lr * args.min_lr_ratio,
    )
    decay_mask = lambda params: jax.tree.map(lambda p: p.ndim >= 2, params)
    optimizer = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(
            learning_rate=lr_schedule,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=args.weight_decay,
            mask=decay_mask,
        ),
    )

    train_cfg = peft_trainer.TrainingConfig(
        eval_every_n_steps=args.eval_every,
        max_steps=max_steps,
        gradient_accumulation_steps=args.grad_accum if args.grad_accum > 1 else None,
        data_sharding_axis=("fsdp",),
        pbar_description="Stage 3 SFT",
    )

    t0 = time.time()
    # `with mesh:` sets physical_mesh for Tunix's internal `sharding_utils.shard_input`
    with mesh:
        trainer = (
            peft_trainer.PeftTrainer(model, optimizer, train_cfg)
            .with_gen_model_input_fn(gen_model_input_fn)
            .with_loss_fn(sft_loss_fn, has_aux=False)
        )
        trainer.train(train_ds, eval_ds)

    elapsed_min = (time.time() - t0) / 60.0
    meta = {"stage": "stage3_sft", "steps": max_steps, "elapsed_min": round(elapsed_min, 2)}
    save_tunix_gemma3(model, os.path.join(out_dir, "best"), meta=meta)
    with open(log_file, "a") as lf:
        lf.write(json.dumps({"event": "complete", **meta}) + "\n")
    print(f"[stage3_sft] COMPLETE in {elapsed_min:.1f} min! Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
