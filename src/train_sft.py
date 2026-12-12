import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

try:
    import wandb
except ImportError:
    wandb = None

from model import MiniAgentGPT, ce_one_chunk_eval, ce_one_chunk_fwd_bwd, load_checkpoint, save_checkpoint
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    coalesced_all_reduce_grads,
    get_peak_bf16_flops,
    init_tpu_distributed,
    query_tpu_telemetry,
)


def get_cosine_lr_mult(step: int, max_steps: int, warmup_steps: int, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    prog = min(1.0, (step - warmup_steps) / max(1, max_steps - warmup_steps))
    return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_sft(
    compiled_eval,
    val_x: np.ndarray,
    val_y: np.ndarray,
    batch_size: int,
    device: torch.device,
    max_batches: int = 40,
    rank: int = 0,
    world_size: int = 1,
) -> float:
    n = len(val_x)
    n_batches = min(max_batches, n // batch_size)
    if n_batches == 0:
        return float("nan")
    loss_sum = 0.0
    n_local = 0
    for b in range(rank, n_batches, world_size):
        s = b * batch_size
        x = torch.from_numpy(val_x[s : s + batch_size].astype(np.int64)).to(device)
        y = torch.from_numpy(val_y[s : s + batch_size].astype(np.int64)).to(device)
        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            loss = compiled_eval(x, y)
        loss_sum += loss.item()
        n_local += 1
    if world_size > 1:
        stats = torch.tensor([loss_sum, float(n_local)], device=device, dtype=torch.float32)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        return float((stats[0] / stats[1].clamp(min=1.0)).item())
    return float(loss_sum / max(1, n_local))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--sft_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/sft"))
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/checkpoints/stage3_sft"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/logs/stage3_sft.jsonl"))
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--ce_chunks", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--grad_checkpoint_every", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--eval_every", type=int, default=250)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--max_hours", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-sudoku-scratch")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-v5e8")
    parser.add_argument("--wandb_run_id", type=str, default="gemma3_270m_stage3_sft")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/wandb"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    if world_size > 1:
        dist.barrier()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_x = np.load(os.path.join(args.sft_dir, "train_x.npy"), mmap_mode="r")
    train_y = np.load(os.path.join(args.sft_dir, "train_y.npy"), mmap_mode="r")
    val_x = np.load(os.path.join(args.sft_dir, "val_x.npy"))
    val_y = np.load(os.path.join(args.sft_dir, "val_y.npy"))

    n_seqs, seq_len = train_x.shape
    seqs_per_step = args.batch_size * args.grad_accum * world_size
    toks_per_step = seqs_per_step * seq_len
    steps_per_epoch = max(1, n_seqs // seqs_per_step)
    max_steps = args.max_steps if args.max_steps > 0 else max(1, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = max(20, int(0.05 * max_steps))

    model, _ = load_checkpoint(args.init_from, device, max_seq_len=max(2048, seq_len))
    model.cfg.ce_chunks = args.ce_chunks
    model.cfg.grad_checkpoint_every = args.grad_checkpoint_every
    model.cfg.z_loss_weight = 5e-5
    broadcast_model(model, world_size)

    if is_main:
        print(
            f"=== Stage 3 SFT | chips={world_size} | init={args.init_from} | n_seqs={n_seqs:,} (len={seq_len}) | "
            f"B_per_chip={args.batch_size} CH={args.ce_chunks} GA={args.grad_accum} ({toks_per_step:,} tok/step) | "
            f"steps={max_steps} (~{args.epochs:.1f} epochs, {max_steps * toks_per_step / 1e6:.1f}M tok) ===",
            flush=True,
        )

    wb_run = None
    if is_main and wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name="stage3_sft",
            id=args.wandb_run_id,
            resume="allow",
            dir=args.wandb_dir,
            config={**vars(args), "world_size": world_size, "toks_per_step": toks_per_step},
        )
        print(f"[W&B] Stage 3 SFT URL: {wb_run.url}", flush=True)

    decay_params, nodecay_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        p.grad = torch.zeros_like(p.data)
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    all_params = decay_params + nodecay_params

    lr_t = torch.tensor(args.lr, device=device, dtype=torch.float32)
    clip_t = torch.tensor(args.grad_clip, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr_t,
        betas=(0.9, 0.95),
        eps=1e-8,
        capturable=True,
    )

    def _zero_grads():
        for p in all_params:
            p.grad.zero_()

    def _clip_grads(clip_max: torch.Tensor) -> torch.Tensor:
        if world_size > 1:
            coalesced_all_reduce_grads(all_params, world_size, average=True, use_bf16=True)
        sq_sum = torch.zeros((), device=clip_max.device, dtype=torch.float32)
        for p in all_params:
            sq_sum = sq_sum + p.grad.float().pow(2).sum()
        gn = torch.sqrt(sq_sum + 1e-12)
        coef = torch.clamp(clip_max / (gn + 1e-6), max=1.0)
        for p in all_params:
            p.grad.mul_(coef)
        return gn

    compiled_zero = torch.compile(_zero_grads, backend="tpu", dynamic=False)
    compiled_clip = torch.compile(_clip_grads, backend="tpu", dynamic=False)
    compiled_step = torch.compile(opt.step, backend="tpu", dynamic=False)
    compiled_hidden = torch.compile(model.forward_hidden, backend="tpu", dynamic=False)
    inv_grad_accum = 1.0 / float(args.grad_accum)
    ce_chunks = max(1, int(model.cfg.ce_chunks))
    assert (args.batch_size * seq_len) % ce_chunks == 0, (
        f"B*T ({args.batch_size * seq_len}) must be divisible by ce_chunks ({ce_chunks})"
    )
    n_chunk = (args.batch_size * seq_len) // ce_chunks
    z_loss_w = float(model.cfg.z_loss_weight)

    @torch.no_grad()
    def _ce_one_chunk(h_3d, t_2d, m_2d, c_idx, w_bf16, w_grad, dx_3d, loss_acc, inv_n_scaled):
        ce_one_chunk_fwd_bwd(
            h_3d, t_2d, m_2d, c_idx, w_bf16, w_grad, dx_3d, loss_acc, inv_n_scaled, z_loss_weight=z_loss_w
        )

    compiled_ce_chunk = torch.compile(_ce_one_chunk, backend="tpu", dynamic=False)
    compiled_eval_chunk = torch.compile(ce_one_chunk_eval, backend="tpu", dynamic=False)
    c_idxs = [torch.tensor(i, device=device, dtype=torch.int32) for i in range(ce_chunks)]

    @torch.no_grad()
    def compiled_eval(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            h = compiled_hidden(x)
        h_3d = h.to(torch.bfloat16).reshape(ce_chunks, n_chunk, model.cfg.d_model)
        t_2d = y.reshape(ce_chunks, n_chunk)
        m_2d = t_2d != -100
        w_bf16 = model.output_weight.detach().to(torch.bfloat16)
        ce_sum = torch.zeros((), device=device, dtype=torch.float32)
        for ci in c_idxs:
            compiled_eval_chunk(h_3d, t_2d, m_2d, ci, w_bf16, ce_sum)
        return ce_sum / m_2d.sum().clamp(min=1).float()

    model.eval()
    init_val = eval_sft(compiled_eval, val_x, val_y, args.batch_size, device, rank=rank, world_size=world_size)
    if is_main:
        print(f"[stage3_sft] step=0 init val_loss={init_val:.4f}", flush=True)
        with open(args.log_file, "a") as lf:
            lf.write(json.dumps({"stage": "stage3_sft", "event": "eval", "step": 0, "val_loss": round(init_val, 4)}) + "\n")
        if wb_run is not None:
            wb_run.log({"val/sft_loss": init_val}, step=0)

    best_val = init_val
    local_perm = rng.permutation(n_seqs)[rank::world_size]
    cursor = 0
    t_start = time.time()
    t_int = t_start
    int_steps = 0

    for step in range(max_steps):
        model.train()
        compiled_zero()
        step_loss = torch.zeros((), device=device, dtype=torch.float32)

        for _ in range(args.grad_accum):
            if cursor + args.batch_size > len(local_perm):
                local_perm = rng.permutation(n_seqs)[rank::world_size]
                cursor = 0
            idxs = local_perm[cursor : cursor + args.batch_size]
            cursor += args.batch_size
            x = torch.from_numpy(np.asarray(train_x[idxs], dtype=np.int64)).to(device)
            y = torch.from_numpy(np.asarray(train_y[idxs], dtype=np.int64)).to(device)
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                h = compiled_hidden(x)
            with torch.no_grad():
                h_3d = h.detach().to(torch.bfloat16).reshape(ce_chunks, n_chunk, model.cfg.d_model)
                t_2d = y.reshape(ce_chunks, n_chunk)
                m_2d = t_2d != -100
                inv_n_scaled = inv_grad_accum / m_2d.sum().clamp(min=1).float()
                w_bf16 = model.output_weight.detach().to(torch.bfloat16)
                dx_3d = torch.empty((ce_chunks, n_chunk, model.cfg.d_model), device=device, dtype=h.dtype)
                for ci in c_idxs:
                    compiled_ce_chunk(
                        h_3d, t_2d, m_2d, ci, w_bf16, model.output_weight.grad, dx_3d, step_loss, inv_n_scaled
                    )
            h.backward(dx_3d.reshape_as(h))

        lr_mult = get_cosine_lr_mult(step, max_steps, warmup_steps, args.min_lr_ratio)
        lr_t.fill_(args.lr * lr_mult)
        gn = compiled_clip(clip_t)
        compiled_step()
        torch.accelerator.synchronize()
        int_steps += 1

        if (step + 1) % args.log_every == 0 or step == 0:
            if world_size > 1:
                dist.all_reduce(step_loss, op=dist.ReduceOp.SUM)
                step_loss.div_(float(world_size))
            torch.accelerator.synchronize()
            if is_main:
                now = time.time()
                dt = now - t_int
                tok_s = (int_steps * toks_per_step) / max(1e-3, dt)
                tpu_tel = query_tpu_telemetry() if ((step + 1) % (args.log_every * 4) == 0 or step == 0) else {}
                rec = {
                    "stage": "stage3_sft",
                    "step": step + 1,
                    "epoch": round((step + 1) / steps_per_epoch, 3),
                    "loss": round(step_loss.item(), 4),
                    "grad_norm": round(gn.item(), 3),
                    "lr": round(args.lr * lr_mult, 7),
                    "tok_per_sec": round(tok_s, 1),
                    "elapsed_min": round((now - t_start) / 60.0, 2),
                    **tpu_tel,
                }
                print(
                    f"[stage3_sft] step={step+1:4d}/{max_steps} (ep={rec['epoch']:.2f}) | "
                    f"loss={rec['loss']:.4f} | gn={rec['grad_norm']:.2f} | lr={rec['lr']:.2e} | "
                    f"{tok_s/1e3:6.1f}k tok/s | elapsed={rec['elapsed_min']:.1f}m",
                    flush=True,
                )
                with open(args.log_file, "a") as lf:
                    lf.write(json.dumps(rec) + "\n")
                if wb_run is not None:
                    wb_run.log({
                        "train/sft_loss": rec["loss"],
                        "train/grad_norm": rec["grad_norm"],
                        "train/lr": rec["lr"],
                        "train/epoch": rec["epoch"],
                        "perf/tok_per_sec": tok_s,
                        **tpu_tel,
                    }, step=step + 1)
            t_int = time.time()
            int_steps = 0

            stop_flag = torch.tensor(
                [1 if (time.time() - t_start) / 3600.0 >= args.max_hours else 0],
                device=device,
                dtype=torch.int32,
            )
            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
            if stop_flag.item() > 0:
                if is_main:
                    print(f"[stage3_sft] Reached max_hours={args.max_hours}h at step {step+1}. Stopping.", flush=True)
                break

        if (step + 1) % args.eval_every == 0:
            model.eval()
            vl = eval_sft(compiled_eval, val_x, val_y, args.batch_size, device, rank=rank, world_size=world_size)
            if is_main:
                print(f"[stage3_sft EVAL] step={step+1} | val_loss={vl:.4f} (best={best_val:.4f})", flush=True)
                with open(args.log_file, "a") as lf:
                    lf.write(json.dumps({"stage": "stage3_sft", "event": "eval", "step": step + 1, "val_loss": round(vl, 4)}) + "\n")
                if wb_run is not None:
                    wb_run.log({"val/sft_loss": vl}, step=step + 1)
                if vl < best_val:
                    best_val = vl
                    save_checkpoint(model, os.path.join(args.out_dir, "best.pt"), extra={"step": step + 1, "val_loss": vl})
                save_checkpoint(model, os.path.join(args.out_dir, "latest.pt"), extra={"step": step + 1, "val_loss": vl})
            if world_size > 1:
                dist.barrier()
            t_int = time.time()
            int_steps = 0

    model.eval()
    final_val = eval_sft(compiled_eval, val_x, val_y, args.batch_size, device, max_batches=60, rank=rank, world_size=world_size)
    if is_main:
        print(f"[stage3_sft FINAL EVAL] val_loss={final_val:.4f} (best={best_val:.4f})", flush=True)
        with open(args.log_file, "a") as lf:
            lf.write(json.dumps({"stage": "stage3_sft", "event": "final_eval", "step": step + 1, "val_loss": round(final_val, 4)}) + "\n")
        save_checkpoint(model, os.path.join(args.out_dir, "final.pt"), extra={"step": step + 1, "val_loss": final_val})
        if final_val <= best_val or not os.path.exists(os.path.join(args.out_dir, "best.pt")):
            save_checkpoint(model, os.path.join(args.out_dir, "best.pt"), extra={"step": step + 1, "val_loss": final_val})
        print(f"[stage3_sft] COMPLETE in {(time.time()-t_start)/60.0:.1f} min!", flush=True)
    if world_size > 1:
        dist.barrier()
    cleanup_distributed(world_size)
    if is_main and wb_run is not None:
        try:
            wb_run.log({"val/sft_loss": final_val}, step=step + 1)
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
