#!/usr/bin/env python3
"""Stage 3: Native Tunix (flax.nnx) SFT on 7 Non-Sudoku CSP Environments (8x TPU v5e).

Uses Tunix `PeftTrainer` (`tunix.sft.peft_trainer.PeftTrainer`, `TrainingConfig`) for
full-parameter fine-tuning of `tunix.models.gemma3.model.Gemma3(ModelConfig.gemma3_270m())`
loaded directly from the Stage 2 HF `model.safetensors` export via Tunix's built-in
`params_safetensors.create_model_from_safe_tensors`.

Uses Google's built-in `tokamax.linear_softmax_cross_entropy_loss` (`mosaic_tpu` Pallas kernel)
with exact assistant-only loss masking (`y != -100`) on 8-way data-parallel TPU v5e.
"""
import argparse
import json
import os
import time
from typing import Any, Dict

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
import optax
import tokamax
from flax import nnx
from jax.sharding import PartitionSpec as P
from tunix.sft import peft_trainer
from tunix.sft import utils as tunix_sft_utils

try:
    import wandb
except ImportError:
    wandb = None

from gemma3_maxtext_cfg import query_tpu_telemetry
from tunix_rollout import forward_hidden_tunix, load_tunix_model, make_tunix_mesh, save_tunix_ckpt


def make_sft_loss_fn(mesh: shd.Mesh, data_axis: str = "dp"):
    """Build a Tunix `PeftTrainer`-compatible masked CE loss via tokamax Mosaic TPU kernel."""

    def _local_masked_ce(hl, wl, yl):
        valid = (yl != -100).astype(jnp.float32).reshape(-1)
        safe_y = jnp.where(yl != -100, yl, 0).reshape(-1)
        per_tok = tokamax.linear_softmax_cross_entropy_loss(
            hl.reshape(-1, hl.shape[-1]),
            safe_y,
            wl.T,
            reduction="none",
            implementation="mosaic_tpu",
        )
        loss_sum = jax.lax.psum(jnp.sum(per_tok * valid), data_axis)
        cnt_sum = jax.lax.psum(jnp.sum(valid), data_axis)
        return loss_sum / jnp.maximum(cnt_sum, 1.0)

    sharded_ce = jax.shard_map(
        _local_masked_ce,
        mesh=mesh,
        in_specs=(P(data_axis, None, None), P(None, None), P(data_axis, None)),
        out_specs=P(),
        check_vma=False,
    )

    def loss_fn(
        model,
        input_tokens: jax.Array,
        target_tokens: jax.Array,
        positions: jax.Array,
        attention_mask: jax.Array,
    ) -> jax.Array:
        hidden = forward_hidden_tunix(model, input_tokens, positions, attention_mask, compute_dtype=jnp.bfloat16)
        w_emb = model.embedder.input_embedding[...].astype(jnp.bfloat16)
        return sharded_ce(hidden, w_emb, target_tokens)

    return loss_fn


def make_sft_gen_model_input_fn():
    """Convert batch dict {'x': [B, T], 'y': [B, T]} into Tunix Gemma3 forward inputs."""

    def gen_model_input_fn(batch: Dict[str, Any]) -> Dict[str, Any]:
        x = batch["x"]
        y = batch["y"]
        B, T = x.shape
        positions = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
        attn_mask = tunix_sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
        return {
            "input_tokens": x,
            "target_tokens": y,
            "positions": positions,
            "attention_mask": attn_mask,
        }

    return gen_model_input_fn


def eval_sft_loss(
    jit_eval_fn,
    model,
    val_x: np.ndarray,
    val_y: np.ndarray,
    global_batch_size: int,
    batch_sharding,
    max_batches: int = 24,
) -> float:
    n = len(val_x)
    n_batches = min(max_batches, n // global_batch_size)
    if n_batches <= 0:
        return float("nan")
    graphdef, state = nnx.split(model)
    tot = 0.0
    for b in range(n_batches):
        s = b * global_batch_size
        xb = jax.device_put(np.asarray(val_x[s : s + global_batch_size], dtype=np.int32), batch_sharding)
        yb = jax.device_put(np.asarray(val_y[s : s + global_batch_size], dtype=np.int32), batch_sharding)
        loss = jit_eval_fn(graphdef, state, xb, yb)
        tot += float(jax.device_get(loss))
    return tot / n_batches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True, help="Stage 2 MaxText Orbax checkpoint or Tunix checkpoint")
    parser.add_argument("--sft_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/sft"))
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage3_sft"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/logs/stage3_sft.jsonl"))
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=1)
    parser.add_argument("--epochs", type=float, default=7.0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.02)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--eval_every", type=int, default=500)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--max_hours", type=float, default=2.2)
    parser.add_argument("--remat", action="store_true")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-maxtext-tunix")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-maxtext-tunix-v5e8")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/wandb"))
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    log_file = os.path.abspath(os.path.expanduser(args.log_file))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    n_devices = len(jax.devices())
    mesh = make_tunix_mesh()
    batch_sharding = shd.NamedSharding(mesh, shd.PartitionSpec("dp", None))

    train_x = np.load(os.path.join(os.path.expanduser(args.sft_dir), "train_x.npy"), mmap_mode="r")
    train_y = np.load(os.path.join(os.path.expanduser(args.sft_dir), "train_y.npy"), mmap_mode="r")
    val_x = np.load(os.path.join(os.path.expanduser(args.sft_dir), "val_x.npy"))
    val_y = np.load(os.path.join(os.path.expanduser(args.sft_dir), "val_y.npy"))

    n_seqs, seq_len = train_x.shape
    global_micro_batch = args.per_device_batch_size * n_devices
    seqs_per_step = global_micro_batch * args.grad_accum
    toks_per_step = seqs_per_step * seq_len
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    max_steps = args.max_steps if args.max_steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = min(max(1, max_steps - 1), max(20, int(0.05 * max_steps)))

    print(
        f"=== Tunix Stage 3 SFT (PeftTrainer) | chips={n_devices} | init={args.init_from} | "
        f"n_seqs={n_seqs:,} (len={seq_len}) | B_dev={args.per_device_batch_size} GA={args.grad_accum} "
        f"({toks_per_step:,} tok/step) | steps={max_steps} (~{args.epochs:.1f} epochs) | lr={args.lr} ===",
        flush=True,
    )

    # Load Stage 2 HF safetensors (or Tunix Orbax) into Tunix flax.nnx Gemma3 (replicated FP32 master params)
    model, _ = load_tunix_model(args.init_from, mesh, param_dtype=jnp.float32, remat=args.remat)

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
        optax.adamw(learning_rate=lr_schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=args.weight_decay, mask=decay_mask),
    )

    sft_loss_fn = make_sft_loss_fn(mesh, data_axis="dp")
    eval_loss_fn = sft_loss_fn
    gen_input_fn = make_sft_gen_model_input_fn()

    train_cfg = peft_trainer.TrainingConfig(
        eval_every_n_steps=max_steps + 10,
        max_steps=max_steps,
        gradient_accumulation_steps=args.grad_accum if args.grad_accum > 1 else None,
        data_sharding_axis=("dp",),
        pbar_description=None,
    )
    with jax.set_mesh(mesh):
        trainer = (
            peft_trainer.PeftTrainer(model, optimizer, train_cfg)
            .with_gen_model_input_fn(gen_input_fn)
            .with_loss_fn(sft_loss_fn, has_aux=False)
        )

    @jax.jit
    def jit_eval_step(graphdef, state, xb, yb):
        m = nnx.merge(graphdef, state)
        inp = gen_input_fn({"x": xb, "y": yb})
        return eval_loss_fn(m, **inp)

    wb_run = None
    if wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        try:
            wb_run = wandb.init(
                project=args.wandb_project,
                group=args.wandb_group,
                name="stage3_sft",
                dir=args.wandb_dir,
                config={**vars(args), "n_devices": n_devices, "toks_per_step": toks_per_step, "framework": "tunix-0.1.5"},
            )
            print(f"[W&B] Stage 3 SFT URL: {wb_run.url}", flush=True)
        except Exception as e:
            print(f"[W&B] Init warning: {e}", flush=True)

    with jax.set_mesh(mesh):
        init_val = eval_sft_loss(jit_eval_step, model, val_x, val_y, global_micro_batch, batch_sharding, max_batches=16)
    print(f"[stage3_sft] step=0 init val_loss={init_val:.4f}", flush=True)
    with open(log_file, "a") as lf:
        lf.write(json.dumps({"stage": "stage3_sft", "event": "eval", "step": 0, "val_loss": round(init_val, 4)}) + "\n")
    if wb_run is not None:
        wb_run.log({"val/sft_loss": init_val}, step=0)

    best_val = init_val
    t_start = time.time()
    t_int = t_start
    int_steps = 0
    step_done = 0

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(n_seqs)
    cursor = 0

    def _next_microbatch_list(n_mb: int):
        nonlocal perm, cursor
        out = []
        for _ in range(n_mb):
            if cursor + global_micro_batch > n_seqs:
                perm = rng.permutation(n_seqs)
                cursor = 0
            idx = perm[cursor : cursor + global_micro_batch]
            cursor += global_micro_batch
            out.append({
                "x": np.asarray(train_x[idx], dtype=np.int32),
                "y": np.asarray(train_y[idx], dtype=np.int32),
            })
        return out

    with jax.set_mesh(mesh):
        jitted_train_step, _ = trainer.jit_train_and_eval_step(skip_jit=False)
        for step in range(max_steps):
            mb_list = _next_microbatch_list(args.grad_accum)
            step_losses = []
            for mb in mb_list:
                sharded_mb = jax.tree.map(lambda a: jax.device_put(a, batch_sharding), mb)
                loss_out = jitted_train_step(trainer.model, trainer.optimizer, sharded_mb)
                loss_val = loss_out[0] if isinstance(loss_out, tuple) else loss_out
                step_losses.append(loss_val)
            step_done = step + 1
            int_steps += 1

            if step == 0:
                jax.block_until_ready(step_losses[-1])
                print(
                    f"[stage3_sft] Step 1 compiled & ran in {time.time() - t_start:.1f}s "
                    f"(loss={float(jax.device_get(step_losses[-1])):.4f})",
                    flush=True,
                )
                t_int = time.time()
                int_steps = 0

            if step_done % args.log_every == 0 or step == 0:
                mean_loss = float(np.mean([float(jax.device_get(l)) for l in step_losses]))
                now = time.time()
                dt = max(1e-3, now - t_int)
                tok_s = (int_steps * toks_per_step) / dt if int_steps > 0 else 0.0
                lr_cur = float(lr_schedule(step))
                tpu_tel = query_tpu_telemetry() if (step_done % (args.log_every * 4) == 0 or step == 0) else {}
                rec = {
                    "stage": "stage3_sft",
                    "step": step_done,
                    "epoch": round(step_done / steps_per_epoch, 3),
                    "loss": round(mean_loss, 4),
                    "lr": round(lr_cur, 7),
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_min": round((now - t_start) / 60.0, 2),
                    **tpu_tel,
                }
                print(
                    f"[stage3_sft] step={step_done:5d}/{max_steps} (ep={rec['epoch']:.2f}) | "
                    f"loss={rec['loss']:.4f} | lr={lr_cur:.2e} | {tok_s/1e3:6.1f}k tok/s | elapsed={rec['elapsed_min']:.1f}m",
                    flush=True,
                )
                with open(log_file, "a") as lf:
                    lf.write(json.dumps(rec) + "\n")
                if wb_run is not None:
                    wb_run.log(
                        {
                            "train/sft_loss": rec["loss"],
                            "train/lr": lr_cur,
                            "train/epoch": rec["epoch"],
                            "perf/tok_per_sec": tok_s,
                            **tpu_tel,
                        },
                        step=step_done,
                    )
                if step != 0:
                    t_int = time.time()
                    int_steps = 0

                if (now - t_start) / 3600.0 >= args.max_hours:
                    print(f"[stage3_sft] Reached max_hours={args.max_hours:.2f}h at step {step_done}. Stopping cleanly.", flush=True)
                    break

            if step_done % args.eval_every == 0:
                vl = eval_sft_loss(jit_eval_step, model, val_x, val_y, global_micro_batch, batch_sharding, max_batches=16)
                print(f"[stage3_sft EVAL] step={step_done} | val_loss={vl:.4f} (best={best_val:.4f})", flush=True)
                with open(log_file, "a") as lf:
                    lf.write(json.dumps({"stage": "stage3_sft", "event": "eval", "step": step_done, "val_loss": round(vl, 4)}) + "\n")
                if wb_run is not None:
                    wb_run.log({"val/sft_loss": vl}, step=step_done)
                if vl < best_val:
                    best_val = vl
                    save_tunix_ckpt(model, os.path.join(out_dir, "best"), meta={"stage": "stage3_sft", "step": step_done, "val_loss": round(vl, 4)})
                t_int = time.time()
                int_steps = 0

        final_val = eval_sft_loss(jit_eval_step, model, val_x, val_y, global_micro_batch, batch_sharding, max_batches=32)
        elapsed_min = (time.time() - t_start) / 60.0
        print(f"[stage3_sft FINAL EVAL] step={step_done} | val_loss={final_val:.4f} (best={best_val:.4f})", flush=True)
        with open(log_file, "a") as lf:
            lf.write(json.dumps({"stage": "stage3_sft", "event": "final_eval", "step": step_done, "val_loss": round(final_val, 4), "elapsed_min": round(elapsed_min, 2)}) + "\n")

        if final_val <= best_val or not os.path.exists(os.path.join(out_dir, "best")):
            save_tunix_ckpt(model, os.path.join(out_dir, "best"), meta={"stage": "stage3_sft", "step": step_done, "val_loss": round(final_val, 4)})
        save_tunix_ckpt(model, os.path.join(out_dir, "final"), meta={"stage": "stage3_sft", "step": step_done, "val_loss": round(final_val, 4)})
        print(f"[stage3_sft] COMPLETE in {elapsed_min:.1f} min! Saved best & final to {out_dir}", flush=True)

    if wb_run is not None:
        try:
            wb_run.log({"val/sft_loss": final_val}, step=step_done)
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
