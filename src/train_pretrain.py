import argparse
import glob
import json
import math
import os
import re
import subprocess
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch_tpu

try:
    import wandb
except ImportError:
    wandb = None

from config import ModelConfig
from model import MiniAgentGPT, ce_one_chunk_eval, ce_one_chunk_fwd_bwd, load_checkpoint, save_checkpoint
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    coalesced_all_reduce_grads,
    get_peak_bf16_flops,
    init_tpu_distributed,
    query_tpu_telemetry,
)


class DomainShardLoader:
    """Memory-mapped uint32 token shard loader with domain-weighted sampling."""

    def __init__(
        self,
        shards_root: str,
        domain_weights: Dict[str, float],
        seq_len: int,
        seed: int = 42,
        cursor_state: dict = None,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.shards_root = shards_root
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.rng = np.random.default_rng(seed + rank * 10007)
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
            files = sorted(glob.glob(os.path.join(shards_root, dom, "train_*.bin")))
            if not files:
                raise FileNotFoundError(f"No train_*.bin shards found for domain '{dom}' in {shards_root}")
            self.domains.append(dom)
            self.probs.append(w)
            total_w += w
            self.shards[dom] = files
            if cursor_state and dom in cursor_state:
                base_shard = cursor_state[dom]["shard_idx"] % len(files)
                base_pos = cursor_state[dom]["pos"]
                self.shard_idx[dom] = (base_shard + rank) % len(files)
                self.pos[dom] = base_pos + (rank * seq_len * 1024 if len(files) < world_size else 0)
            else:
                self.shard_idx[dom] = rank % len(files)
                self.pos[dom] = 0
            self._open_shard(dom)
            if not (cursor_state and dom in cursor_state) and world_size > 1 and len(files) < world_size:
                # Stagger starting position across ranks within a single shard
                shard_len = len(self.mmaps[dom])
                self.pos[dom] = (rank * (shard_len // world_size)) % max(1, shard_len - seq_len - 1)

        self.probs = [p / total_w for p in self.probs]

    def _open_shard(self, dom: str):
        path = self.shards[dom][self.shard_idx[dom]]
        self.mmaps[dom] = np.memmap(path, dtype=np.uint32, mode="r")
        if self.pos[dom] + self.seq_len + 1 >= len(self.mmaps[dom]):
            self.pos[dom] = 0

    def _sample_seq(self, dom: str) -> Tuple[np.ndarray, np.ndarray]:
        mm = self.mmaps[dom]
        p = self.pos[dom]
        need = self.seq_len + 1
        if p + need > len(mm):
            fresh = sorted(glob.glob(os.path.join(self.shards_root, dom, "train_*.bin")))
            if len(fresh) > len(self.shards[dom]):
                self.shards[dom] = fresh
            self.shard_idx[dom] = (self.shard_idx[dom] + 1) % len(self.shards[dom])
            self.pos[dom] = int(self.rng.integers(0, min(4096, max(1, self.seq_len))))
            self._open_shard(dom)
            mm = self.mmaps[dom]
            p = self.pos[dom]
        chunk = mm[p : p + need].astype(np.int64)
        self.pos[dom] = p + self.seq_len
        return chunk[:-1], chunk[1:]

    def next_batch(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        dom_choices = self.rng.choice(len(self.domains), size=batch_size, p=self.probs)
        xs = np.empty((batch_size, self.seq_len), dtype=np.int64)
        ys = np.empty((batch_size, self.seq_len), dtype=np.int64)
        for i, d_idx in enumerate(dom_choices):
            x, y = self._sample_seq(self.domains[d_idx])
            xs[i] = x
            ys[i] = y
        return torch.from_numpy(xs), torch.from_numpy(ys)

    def state_dict(self) -> dict:
        return {
            dom: {"shard_idx": self.shard_idx[dom], "pos": self.pos[dom]}
            for dom in self.domains
        }


class HybridMuonAdamW:
    """Zero-recompile TPU-compiled Muon (2D hidden weights) + AdamW (embeddings & norms)."""

    def __init__(
        self,
        model: MiniAgentGPT,
        device: torch.device,
        muon_lr: float = 1.5e-3,
        adam_lr: float = 6e-4,
        muon_wd: float = 0.02,
        adam_wd: float = 0.01,
        grad_clip: float = 1.0,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.muon_base_lr = muon_lr
        self.adam_base_lr = adam_lr
        self.muon_wd = muon_wd
        self.grad_clip = grad_clip

        self.muon_params: List[nn.Parameter] = []
        self.muon_scales: List[float] = []
        self.muon_bufs: List[torch.Tensor] = []
        adam_decay: List[nn.Parameter] = []
        adam_nodecay: List[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and "tok_emb" not in name and "lm_head" not in name:
                self.muon_params.append(p)
                self.muon_scales.append(0.2 * math.sqrt(max(p.shape[0], p.shape[1])))
                self.muon_bufs.append(torch.zeros_like(p.data))
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.all_params = list(self.muon_params) + adam_decay + adam_nodecay
        self.adam_lr_t = torch.tensor(adam_lr, device=device, dtype=torch.float32)
        self.muon_lr_t = torch.tensor(muon_lr, device=device, dtype=torch.float32)
        self.clip_t = torch.tensor(grad_clip, device=device, dtype=torch.float32)

        self.adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": adam_wd},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=self.adam_lr_t,
            betas=(0.9, 0.95),
            eps=1e-8,
            capturable=True,
        )
        self._compiled_adam = torch.compile(self.adam.step, backend="tpu", dynamic=False)

        muon_params = self.muon_params
        muon_bufs = self.muon_bufs
        muon_scales = self.muon_scales
        all_params = self.all_params

        for p in self.all_params:
            p.grad = torch.zeros_like(p.data)

        def _zero_grads():
            for p in all_params:
                p.grad.zero_()

        self._compiled_zero_grad = torch.compile(_zero_grads, backend="tpu", dynamic=False)

        def _clip_and_muon(muon_lr_tensor: torch.Tensor, clip_max: torch.Tensor) -> torch.Tensor:
            if world_size > 1:
                coalesced_all_reduce_grads(all_params, world_size, average=True, use_bf16=True)

            sq_sum = torch.zeros((), device=muon_lr_tensor.device, dtype=torch.float32)
            for p in all_params:
                g = p.grad
                sq_sum = sq_sum + g.float().pow(2).sum()
            grad_norm = torch.sqrt(sq_sum + 1e-12)
            clip_coef = torch.clamp(clip_max / (grad_norm + 1e-6), max=1.0)

            for p in all_params:
                p.grad.mul_(clip_coef)

            a, b, c = 3.4445, -4.7750, 2.0315
            wd_factor = 1.0 - muon_lr_tensor * muon_wd
            if world_size > 1:
                # 8-way sharded Muon Newton-Schulz: each chip orthogonalizes 1/world_size of 2D matrices
                ranks = list(range(world_size))
                upd_parts = []
                for idx, (p, buf, sc) in enumerate(zip(muon_params, muon_bufs, muon_scales)):
                    g = p.grad
                    buf.mul_(0.95).add_(g, alpha=0.05)
                    if idx % world_size == rank:
                        u = g.add(buf, alpha=0.95)
                        u_norm = u.float().norm() + 1e-7
                        X = (u.float() / u_norm).bfloat16()
                        transposed = X.size(0) > X.size(1)
                        if transposed:
                            X = X.T
                        for _ in range(5):
                            A = X @ X.T
                            B = b * A + c * (A @ A)
                            X = a * X + B @ X
                        if transposed:
                            X = X.T
                        upd_parts.append((X * (muon_lr_tensor * sc).bfloat16()).reshape(-1))
                    else:
                        upd_parts.append(torch.zeros(p.numel(), device=p.device, dtype=torch.bfloat16))
                flat_upd = funcol.all_reduce(torch.cat(upd_parts), "sum", ranks)
                off = 0
                for p in muon_params:
                    n = p.numel()
                    p.data.mul_(wd_factor).sub_(flat_upd[off : off + n].view_as(p).float())
                    off += n
            else:
                for p, buf, sc in zip(muon_params, muon_bufs, muon_scales):
                    g = p.grad
                    buf.mul_(0.95).add_(g, alpha=0.05)
                    u = g.add(buf, alpha=0.95)
                    u_norm = u.float().norm() + 1e-7
                    X = (u.float() / u_norm).bfloat16()
                    transposed = X.size(0) > X.size(1)
                    if transposed:
                        X = X.T
                    for _ in range(5):
                        A = X @ X.T
                        B = b * A + c * (A @ A)
                        X = a * X + B @ X
                    if transposed:
                        X = X.T
                    p.data.mul_(wd_factor).sub_(X.float() * (muon_lr_tensor * sc))
            return grad_norm

        self._compiled_clip_and_muon = torch.compile(_clip_and_muon, backend="tpu", dynamic=False)

    def zero_grad(self):
        self._compiled_zero_grad()

    def step(self, lr_mult: float) -> torch.Tensor:
        self.muon_lr_t.fill_(self.muon_base_lr * lr_mult)
        self.adam_lr_t.fill_(self.adam_base_lr * lr_mult)
        grad_norm = self._compiled_clip_and_muon(self.muon_lr_t, self.clip_t)
        self._compiled_adam()
        return grad_norm


def get_lr_mult(
    step: int,
    max_steps: int,
    warmup_steps: int,
    decay_steps: int,
    min_lr_ratio: float,
    start_step: int = 0,
    resume_warmup: int = 0,
) -> float:
    base = 1.0
    if step < warmup_steps:
        base = (step + 1) / max(1, warmup_steps)
    elif decay_steps > 0:
        decay_start = max_steps - decay_steps
        if step >= decay_start:
            progress = min(1.0, (step - decay_start) / max(1, decay_steps))
            base = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    if resume_warmup > 0 and start_step > 0 and step < start_step + resume_warmup:
        ramp = (step - start_step + 1) / resume_warmup
        base = base * ramp
    return base


@torch.no_grad()
def evaluate_validation(
    compiled_eval,
    shards_root: str,
    domains: List[str],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 20,
    rank: int = 0,
    world_size: int = 1,
) -> Dict[str, float]:
    results = {}
    for dom in domains:
        val_path = os.path.join(shards_root, dom, "val.bin")
        if not os.path.exists(val_path):
            continue
        mm = np.memmap(val_path, dtype=np.uint32, mode="r")
        max_batches = min(eval_batches, (len(mm) - 1) // (batch_size * seq_len))
        if max_batches <= 0:
            continue
        loss_sum = 0.0
        n_local = 0
        for b in range(rank, max_batches, world_size):
            offset = b * batch_size * seq_len
            chunk = mm[offset : offset + batch_size * seq_len + 1].astype(np.int64)
            x = torch.from_numpy(chunk[:-1].reshape(batch_size, seq_len)).to(device)
            y = torch.from_numpy(chunk[1:].reshape(batch_size, seq_len)).to(device)
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                loss = compiled_eval(x, y)
            loss_sum += loss.item()
            n_local += 1
        if world_size > 1:
            stats = torch.tensor([loss_sum, float(n_local)], device=device, dtype=torch.float32)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            mean_loss = float((stats[0] / stats[1].clamp(min=1.0)).item())
        else:
            mean_loss = float(loss_sum / max(1, n_local))
        results[dom] = round(mean_loss, 4)
        results[f"{dom}_ppl"] = round(math.exp(min(20.0, mean_loss)), 2)
    return results


def parse_weights(s: str) -> Dict[str, float]:
    out = {}
    for part in s.split(","):
        k, v = part.strip().split("=")
        out[k.strip()] = float(v.strip())
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["stage1_base", "stage2_midtrain"])
    parser.add_argument("--shards_root", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/shards"))
    parser.add_argument("--domain_weights", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--init_from", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume_warmup", type=int, default=100)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--ce_chunks", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=20500)
    parser.add_argument("--warmup_steps", type=int, default=400)
    parser.add_argument("--decay_steps", type=int, default=0)
    parser.add_argument("--min_lr_ratio", type=float, default=0.05)
    parser.add_argument("--muon_lr", type=float, default=1.5e-3)
    parser.add_argument("--adam_lr", type=float, default=6e-4)
    parser.add_argument("--muon_wd", type=float, default=0.02)
    parser.add_argument("--adam_wd", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument("--eval_every", type=int, default=1000)
    parser.add_argument("--save_every", type=int, default=2000)
    parser.add_argument("--keep_step_ckpts", action="store_true", help="Also keep historical step_*.pt files")
    parser.add_argument("--max_hours", type=float, default=6.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_layers", type=int, default=0, help="Override ModelConfig.n_layers if > 0")
    parser.add_argument("--d_model", type=int, default=0, help="Override ModelConfig.d_model if > 0")
    parser.add_argument("--d_ff", type=int, default=0, help="Override ModelConfig.d_ff if > 0")
    parser.add_argument("--grad_checkpoint_every", type=int, default=0)
    parser.add_argument("--max_seq_len_cfg", type=int, default=2048)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-sudoku-scratch")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-v5e8")
    parser.add_argument("--wandb_run_id", type=str, default="")
    parser.add_argument("--wandb_resume", type=str, default="allow")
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
    np.random.seed(args.seed + rank)

    start_step = 0
    cursor_state = None
    tokens_seen = 0
    latest_ckpt = os.path.join(args.out_dir, "latest.pt")

    max_cfg_len = max(args.max_seq_len_cfg, args.seq_len)
    if args.resume and os.path.exists(latest_ckpt):
        if is_main:
            print(f"Resuming {args.stage} from {latest_ckpt}", flush=True)
        model, extra = load_checkpoint(latest_ckpt, device, max_seq_len=max_cfg_len)
        model.cfg.ce_chunks = args.ce_chunks
        model.cfg.grad_checkpoint_every = args.grad_checkpoint_every
        start_step = extra.get("step", 0)
        tokens_seen = extra.get("tokens_seen", 0)
        cursor_state = extra.get("cursor_state", None)
    elif args.init_from:
        if is_main:
            print(f"Initializing {args.stage} weights from {args.init_from}", flush=True)
        model, extra = load_checkpoint(args.init_from, device, max_seq_len=max_cfg_len)
        model.cfg.ce_chunks = args.ce_chunks
        model.cfg.grad_checkpoint_every = args.grad_checkpoint_every
        tokens_seen = extra.get("tokens_seen", 0)
    else:
        cfg_kw = dict(max_seq_len=max_cfg_len, ce_chunks=args.ce_chunks, grad_checkpoint_every=args.grad_checkpoint_every)
        if args.n_layers > 0:
            cfg_kw["n_layers"] = args.n_layers
        if args.d_model > 0:
            cfg_kw["d_model"] = args.d_model
        if args.d_ff > 0:
            cfg_kw["d_ff"] = args.d_ff
        cfg = ModelConfig(**cfg_kw)
        model = MiniAgentGPT(cfg).to(device)

    broadcast_model(model, world_size)

    n_params = model.num_parameters()
    n_non_emb = model.num_parameters(non_embedding=True)
    toks_per_step = args.batch_size * args.seq_len * args.grad_accum * world_size
    peak_bf16_flops = get_peak_bf16_flops(world_size)
    if is_main:
        print(
            f"=== {args.stage} | chips={world_size} (peak={peak_bf16_flops/1e12:.0f} TF) | "
            f"params={n_params/1e6:.2f}M (non_emb={n_non_emb/1e6:.2f}M) | "
            f"B_per_chip={args.batch_size} T={args.seq_len} CH={args.ce_chunks} GA={args.grad_accum} ({toks_per_step:,} tok/step) | "
            f"steps={start_step}->{args.max_steps} | max_hours={args.max_hours} ===",
            flush=True,
        )

    # Init W&B (rank 0 only)
    wb_run = None
    if is_main and wandb is not None and args.wandb_project:
        wb_kwargs = dict(
            project=args.wandb_project,
            group=args.wandb_group,
            name=args.stage,
            dir=args.wandb_dir,
            config={
                **model.cfg.to_dict(),
                "stage": args.stage,
                "world_size": world_size,
                "batch_size_per_chip": args.batch_size,
                "global_batch_size": args.batch_size * world_size,
                "seq_len": args.seq_len,
                "grad_accum": args.grad_accum,
                "toks_per_step": toks_per_step,
                "muon_lr": args.muon_lr,
                "adam_lr": args.adam_lr,
                "domain_weights": args.domain_weights,
                "n_params": n_params,
            },
        )
        if args.wandb_run_id:
            wb_kwargs["id"] = args.wandb_run_id
            wb_kwargs["resume"] = args.wandb_resume
        os.makedirs(args.wandb_dir, exist_ok=True)
        wb_run = wandb.init(**wb_kwargs)
        print(f"[W&B] Tracking run: {wb_run.url}", flush=True)

    weights = parse_weights(args.domain_weights)
    loader = DomainShardLoader(
        args.shards_root,
        weights,
        seq_len=args.seq_len,
        seed=args.seed + start_step,
        cursor_state=cursor_state,
        rank=rank,
        world_size=world_size,
    )
    optimizer = HybridMuonAdamW(
        model,
        device=device,
        muon_lr=args.muon_lr,
        adam_lr=args.adam_lr,
        muon_wd=args.muon_wd,
        adam_wd=args.adam_wd,
        grad_clip=args.grad_clip,
        rank=rank,
        world_size=world_size,
    )

    compiled_hidden = torch.compile(model.forward_hidden, backend="tpu", dynamic=False)
    inv_grad_accum = 1.0 / float(args.grad_accum)
    ce_chunks = max(1, int(model.cfg.ce_chunks))
    assert (args.batch_size * args.seq_len) % ce_chunks == 0, (
        f"B*T ({args.batch_size * args.seq_len}) must be divisible by ce_chunks ({ce_chunks})"
    )
    n_chunk = (args.batch_size * args.seq_len) // ce_chunks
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

    # Exact FLOPs/token for Gemma 3 270M hybrid sliding/global attention + 262k LM head
    n_slide_layers = sum(1 for i in range(model.cfg.n_layers) if model.cfg.is_sliding_layer(i))
    n_full_layers = model.cfg.n_layers - n_slide_layers
    attn_dim = model.cfg.n_heads * model.cfg.head_dim
    slide_ctx = min(args.seq_len, model.cfg.sliding_window) if model.cfg.sliding_window > 0 else args.seq_len
    flops_per_tok = 6 * n_params + 12 * attn_dim * (n_full_layers * args.seq_len + n_slide_layers * slide_ctx)

    t_start = time.time()
    t_interval = t_start
    interval_steps = 0
    eval_domains = [d for d in weights.keys() if os.path.exists(os.path.join(args.shards_root, d, "val.bin"))]

    step = start_step
    next_batches = [loader.next_batch(args.batch_size) for _ in range(args.grad_accum)]
    for step in range(start_step, args.max_steps):
        model.train()
        optimizer.zero_grad()
        step_loss = torch.zeros((), device=device, dtype=torch.float32)

        for x_cpu, y_cpu in next_batches:
            x = x_cpu.to(device)
            y = y_cpu.to(device)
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

        lr_mult = get_lr_mult(
            step, args.max_steps, args.warmup_steps, args.decay_steps, args.min_lr_ratio,
            start_step=start_step, resume_warmup=args.resume_warmup if args.resume else 0,
        )
        grad_norm = optimizer.step(lr_mult)
        # Overlap CPU memmap batch preparation with TPU execution before step-boundary sync
        if step + 1 < args.max_steps:
            next_batches = [loader.next_batch(args.batch_size) for _ in range(args.grad_accum)]
        # Step-boundary sync prevents async queue HBM buildup on 16 GiB v5e chips (~4x speedup)
        torch.accelerator.synchronize()
        tokens_seen += toks_per_step
        interval_steps += 1

        if (step + 1) % args.log_every == 0 or step == start_step:
            if world_size > 1:
                dist.all_reduce(step_loss, op=dist.ReduceOp.SUM)
                step_loss.div_(float(world_size))
            torch.accelerator.synchronize()
            if is_main:
                loss_val = step_loss.item()
                gn_val = grad_norm.item()
                now = time.time()
                dt = now - t_interval
                tok_s = (interval_steps * toks_per_step) / max(1e-3, dt)
                elapsed_h = (now - t_start) / 3600.0
                mfu = (flops_per_tok * tok_s) / peak_bf16_flops * 100.0
                rem_steps = args.max_steps - (step + 1)
                eta_h = (rem_steps * toks_per_step / max(1.0, tok_s)) / 3600.0
                tpu_tel = query_tpu_telemetry() if ((step + 1) % (args.log_every * 4) == 0 or step == start_step) else {}
                rec = {
                    "stage": args.stage,
                    "step": step + 1,
                    "tokens_seen_B": round(tokens_seen / 1e9, 4),
                    "loss": round(loss_val, 4),
                    "grad_norm": round(gn_val, 3),
                    "lr_mult": round(lr_mult, 4),
                    "tok_per_sec": round(tok_s, 1),
                    "mfu_pct": round(mfu, 1),
                    "elapsed_h": round(elapsed_h, 3),
                    "eta_h": round(eta_h, 2),
                    **tpu_tel,
                }
                hbm_msg = f" | HBM={tpu_tel['tpu/hbm_used_gib']:.2f}/{tpu_tel['tpu/hbm_total_gib']:.2f}GiB ({tpu_tel['tpu/hbm_util_pct']:.1f}%) duty={tpu_tel['tpu/duty_cycle_pct']:.1f}%" if "tpu/hbm_used_gib" in tpu_tel else ""
                print(
                    f"[{args.stage}] step={step+1:5d}/{args.max_steps} | tok={tokens_seen/1e9:5.3f}B | "
                    f"loss={loss_val:.4f} | gn={gn_val:.2f} | lr_m={lr_mult:.3f} | "
                    f"{tok_s/1e3:6.1f}k tok/s ({mfu:4.1f}% MFU){hbm_msg} | elapsed={elapsed_h:.2f}h | eta={eta_h:.2f}h",
                    flush=True,
                )
                with open(args.log_file, "a") as lf:
                    lf.write(json.dumps(rec) + "\n")
                if wb_run is not None:
                    wb_metrics = {
                        "train/loss": loss_val,
                        "train/grad_norm": gn_val,
                        "train/lr_mult": lr_mult,
                        "train/muon_lr": args.muon_lr * lr_mult,
                        "train/adam_lr": args.adam_lr * lr_mult,
                        "train/tokens_seen_B": tokens_seen / 1e9,
                        "perf/tok_per_sec": tok_s,
                        "perf/mfu_pct": mfu,
                        **tpu_tel,
                    }
                    wb_run.log(wb_metrics, step=step + 1)
            t_interval = time.time()
            interval_steps = 0

        if (step + 1) % args.eval_every == 0:
            model.eval()
            val_metrics = evaluate_validation(
                compiled_eval, args.shards_root, eval_domains, args.batch_size, args.seq_len, device,
                rank=rank, world_size=world_size,
            )
            if is_main:
                val_rec = {"stage": args.stage, "event": "eval", "step": step + 1, "tokens_seen_B": round(tokens_seen / 1e9, 4), **val_metrics}
                print(f"[{args.stage} EVAL] step={step+1} | {val_metrics}", flush=True)
                with open(args.log_file, "a") as lf:
                    lf.write(json.dumps(val_rec) + "\n")
                if wb_run is not None:
                    wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=step + 1)
            t_interval = time.time()
            interval_steps = 0

        if (step + 1) % args.save_every == 0:
            if is_main:
                extra = {
                    "stage": args.stage,
                    "step": step + 1,
                    "tokens_seen": tokens_seen,
                    "cursor_state": loader.state_dict(),
                }
                save_checkpoint(model, latest_ckpt, extra=extra)
                if args.keep_step_ckpts:
                    save_checkpoint(model, os.path.join(args.out_dir, f"step_{step+1:06d}.pt"), extra=extra)
                print(f"[{args.stage}] Saved checkpoint at step {step+1}", flush=True)
            if world_size > 1:
                dist.barrier()
            t_interval = time.time()
            interval_steps = 0

        # Synchronized max_hours check on log boundaries (avoids per-step host-TPU sync!)
        if (step + 1) % args.log_every == 0:
            stop_flag = torch.tensor(
                [1 if (time.time() - t_start) / 3600.0 >= args.max_hours else 0],
                device=device,
                dtype=torch.int32,
            )
            if world_size > 1:
                dist.broadcast(stop_flag, src=0)
            if stop_flag.item() > 0:
                if is_main:
                    print(f"[{args.stage}] Reached max_hours={args.max_hours:.2f}h at step {step+1}. Stopping cleanly.", flush=True)
                break

    model.eval()
    val_metrics = evaluate_validation(
        compiled_eval, args.shards_root, eval_domains, args.batch_size, args.seq_len, device,
        eval_batches=32, rank=rank, world_size=world_size,
    )
    final_step = step + 1 if args.max_steps > start_step else start_step
    if is_main:
        final_rec = {"stage": args.stage, "event": "final_eval", "step": final_step, "tokens_seen_B": round(tokens_seen / 1e9, 4), **val_metrics}
        print(f"[{args.stage} FINAL EVAL] step={final_step} | {val_metrics}", flush=True)
        with open(args.log_file, "a") as lf:
            lf.write(json.dumps(final_rec) + "\n")

        extra = {
            "stage": args.stage,
            "step": final_step,
            "tokens_seen": tokens_seen,
            "val_metrics": val_metrics,
            "cursor_state": loader.state_dict(),
        }
        save_checkpoint(model, os.path.join(args.out_dir, "final.pt"), extra=extra)
        save_checkpoint(model, latest_ckpt, extra=extra)
        print(f"[{args.stage}] COMPLETE! Saved final.pt ({tokens_seen/1e9:.3f}B tokens, {(time.time()-t_start)/3600:.2f}h)", flush=True)

    if world_size > 1:
        dist.barrier()
    cleanup_distributed(world_size)
    if is_main and wb_run is not None:
        try:
            wb_run.log({f"val/{k}": v for k, v in val_metrics.items()}, step=final_step)
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
