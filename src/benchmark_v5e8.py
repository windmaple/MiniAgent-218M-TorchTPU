#!/usr/bin/env python3
"""8-chip TPU v5litepod-8 throughput, MFU, and HBM saturation benchmark for MiniAgent-218M."""
import argparse
import time

import torch
import torch.distributed as dist
import torch_tpu

from config import ModelConfig
from model import MiniAgentGPT
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    get_peak_bf16_flops,
    init_tpu_distributed,
    query_tpu_telemetry,
)
from train_pretrain import HybridMuonAdamW


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--ce_chunks", type=int, default=12)
    parser.add_argument("--grad_accum", type=int, default=3)
    parser.add_argument("--warmup_steps", type=int, default=3)
    parser.add_argument("--bench_steps", type=int, default=10)
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0

    torch.manual_seed(42)
    cfg = ModelConfig(max_seq_len=max(2048, args.seq_len), ce_chunks=args.ce_chunks)
    model = MiniAgentGPT(cfg).to(device)
    broadcast_model(model, world_size)

    n_params = model.num_parameters()
    peak_flops = get_peak_bf16_flops(world_size)
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum * world_size

    optimizer = HybridMuonAdamW(model, device=device, rank=rank, world_size=world_size)
    compiled_train = torch.compile(model, backend="tpu", dynamic=False)

    # Pre-generate synthetic batches on device to measure pure TPU compute + ICI all-reduce
    x = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), dtype=torch.long, device=device)
    y = torch.randint(0, cfg.vocab_size, (args.batch_size, args.seq_len), dtype=torch.long, device=device)

    def run_step():
        optimizer.zero_grad()
        step_loss = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(args.grad_accum):
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                loss = compiled_train(x, y) / args.grad_accum
            loss.backward()
            step_loss = step_loss + loss.detach()
        gn = optimizer.step(1.0)
        torch.accelerator.synchronize()
        return step_loss, gn

    if is_main:
        print(
            f"[bench] chips={world_size} | params={n_params/1e6:.2f}M | "
            f"B/chip={args.batch_size} T={args.seq_len} CH={args.ce_chunks} GA={args.grad_accum} "
            f"({toks_per_step:,} global tok/step) | warming up {args.warmup_steps} steps...",
            flush=True,
        )

    for _ in range(args.warmup_steps):
        loss_t, gn_t = run_step()

    t0 = time.time()
    for _ in range(args.bench_steps):
        loss_t, gn_t = run_step()
    dt = time.time() - t0

    if is_main:
        tel = query_tpu_telemetry()
        tok_s = (args.bench_steps * toks_per_step) / max(1e-6, dt)
        flops_per_tok = 6 * n_params + 12 * cfg.n_layers * cfg.d_model * args.seq_len
        mfu = (flops_per_tok * tok_s) / peak_flops * 100.0
        print(
            f"[RESULT] T={args.seq_len} B/chip={args.batch_size} CH={args.ce_chunks} GA={args.grad_accum} | "
            f"{tok_s/1e3:.1f}k tok/s | MFU={mfu:.1f}% | "
            f"HBM={tel.get('tpu/hbm_used_gib', 0):.2f}/{tel.get('tpu/hbm_total_gib', 0):.2f} GiB "
            f"({tel.get('tpu/hbm_util_pct', 0):.1f}%) | duty={tel.get('tpu/duty_cycle_pct', 0):.1f}% | "
            f"loss={loss_t.item():.4f} gn={gn_t.item():.2f} | {dt/args.bench_steps:.3f}s/step",
            flush=True,
        )

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
