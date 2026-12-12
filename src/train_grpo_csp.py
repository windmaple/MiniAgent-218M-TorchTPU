#!/usr/bin/env python3
"""Stage 4: Pure On-Policy Multi-Turn GRPO RL on Non-Sudoku CSP Environments (8x TPU v5e).

Strictly excludes Sudoku! Trains on interactive multi-turn play across:
  futoshiki, kenken, graph_coloring, skyscrapers, grid_set_ops (4x4..9x9), grid_set_ops_sparse (6x6..9x9), minesweeper.
"""
import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

try:
    import wandb
except ImportError:
    wandb = None

from csp_envs import fmt_tool_resp, make_csp_env
from generation import BatchedTPUGenerator
from model import grpo_one_chunk_fwd_bwd, load_checkpoint, lp_one_chunk, save_checkpoint
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    coalesced_all_reduce_grads,
    init_tpu_distributed,
    query_tpu_telemetry,
)


def run_csp_rollouts(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    specs: List[dict],
    max_new_tokens: int = 192,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> Tuple[List[dict], List[float], List[dict]]:
    """Run batched multi-turn interactive rollouts across non-Sudoku CSP environments."""
    envs = [make_csp_env(sp["family"], seed=sp["seed"], difficulty=sp.get("difficulty", "medium")) for sp in specs]
    states = []
    for sp, env in zip(specs, envs):
        init_blanks = getattr(env, "n_blanks", max(1, env.max_turns - 6))
        states.append({
            "family": sp["family"],
            "env": env,
            "tools": env.tool_schema,
            "messages": env.prompt_messages(),
            "assistant_texts": [],
            "assistant_token_spans": [],
            "done": False,
            "solved": False,
            "init_blanks": max(1, init_blanks),
            "malformed": 0,
            "max_turns": min(sp.get("max_turns", env.max_turns), 16),
        })

    max_global_turns = max(st["max_turns"] for st in states) if states else 0
    for turn in range(max_global_turns):
        active_idxs = [i for i, st in enumerate(states) if not st["done"] and turn < st["max_turns"]]
        if not active_idxs:
            break

        prompts = []
        for i in active_idxs:
            st = states[i]
            p_str = tok.format_chat(st["messages"], tools=st["tools"], add_generation_prompt=True)
            prompts.append(tok.encode(p_str))

        gen_lists = generator.generate_many(
            prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
        )

        for idx, p_ids, g_ids in zip(active_idxs, prompts, gen_lists):
            st = states[idx]
            st["assistant_token_spans"].append((p_ids, g_ids))
            clean_ids = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            text = tok.decode(clean_ids, skip_special_tokens=False).strip()
            st["assistant_texts"].append(text)
            st["messages"].append({"role": "assistant", "content": text})

            calls, bad = parse_tool_calls(text)
            st["malformed"] += bad
            if not calls:
                # No tool call emitted -> give brief nudge or end if repeated
                if turn + 1 >= st["max_turns"] or st["malformed"] >= 2:
                    st["done"] = True
                else:
                    st["messages"].append({
                        "role": "tool",
                        "content": fmt_tool_resp({"ok": False, "error": "No valid <tool_call> found. Emit a valid tool call."}),
                    })
                    st["malformed"] += 1
                continue

            call = calls[0]
            env = st["env"]
            resp, solved = env.step(call.get("arguments", {}))
            st["messages"].append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif env.invalid_moves >= 4:
                st["done"] = True

    rewards, infos = [], []
    for st in states:
        env = st["env"]
        solved = 1.0 if st["solved"] else 0.0
        prog = min(1.0, env.valid_moves / max(1, st["init_blanks"]))
        pen = 0.06 * env.invalid_moves + 0.08 * st["malformed"]
        r = solved + 0.35 * prog - pen
        rewards.append(float(r))
        infos.append({
            "env": st["family"],
            "correct": solved,
            "valid_moves": env.valid_moves,
            "invalid_moves": env.invalid_moves,
            "turns": len(st["assistant_texts"]),
        })
    return states, rewards, infos


def build_trajectory_tensor(
    tok: MiniAgentTokenizer,
    st: dict,
    max_seq_len: int = 1536,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert multi-turn rollout state into (x, y, assistant_mask) fixed-length arrays."""
    msgs = st["messages"]
    tools = st["tools"]
    ep_ids: List[int] = []
    ep_mask: List[float] = []
    sys_added = False
    nl_ids = tok.encode("\n")
    for m in msgs:
        role = m["role"]
        content = m["content"]
        if role == "system" and tools and not sys_added:
            sys_added = True
            content = tok.format_system_prompt(tools=tools, custom_system=content)
        h_ids = [tok.im_start_id] + tok.encode(f"{role}\n")
        b_ids = tok.encode(content)
        t_ids = [tok.im_end_id] + nl_ids
        ep_ids.extend(h_ids)
        ep_mask.extend([0.0] * len(h_ids))
        ep_ids.extend(b_ids)
        ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(b_ids))
        ep_ids.extend(t_ids)
        ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(t_ids))

    if len(ep_ids) < 4:
        return None
    if len(ep_ids) > max_seq_len + 1:
        ep_ids = ep_ids[-(max_seq_len + 1) :]
        ep_mask = ep_mask[-(max_seq_len + 1) :]

    x = ep_ids[:-1]
    y = ep_ids[1:]
    m = ep_mask[1:]
    if sum(m) < 1.0:
        return None

    pad = max_seq_len - len(x)
    if pad > 0:
        x = x + [tok.eot_id] * pad
        y = y + [0] * pad
        m = m + [0.0] * pad
    return (
        np.asarray(x, dtype=np.int64),
        np.asarray(y, dtype=np.int64),
        np.asarray(m, dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/checkpoints/stage4_grpo"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/logs/stage4_grpo.jsonl"))
    parser.add_argument("--grpo_steps", type=int, default=200)
    parser.add_argument("--prompts_per_step", type=int, default=32)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--train_seq_len", type=int, default=1792)
    parser.add_argument("--prefill_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--lp_chunks", type=int, default=16)
    parser.add_argument("--grad_checkpoint_every", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=5.0e-6)
    parser.add_argument("--kl_beta", type=float, default=0.06)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--clip_eps_high", type=float, default=0.28)
    parser.add_argument("--ref_refresh_every", type=int, default=50)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--save_every", type=int, default=30)
    parser.add_argument("--max_hours", type=float, default=4.5)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-sudoku-scratch")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-v5e8")
    parser.add_argument("--wandb_run_id", type=str, default="gemma3_270m_stage4_grpo")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/wandb"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    if world_size > 1:
        dist.barrier()

    torch.manual_seed(args.seed + rank)
    rng = random.Random(args.seed)
    tok = MiniAgentTokenizer()

    local_prompts_max = (args.prompts_per_step + world_size - 1) // world_size
    local_rollout_batch = local_prompts_max * args.group_size
    global_rollout_batch = args.prompts_per_step * args.group_size

    if is_main:
        print(
            f"=== Stage 4 Non-Sudoku CSP GRPO RL (chips={world_size}) ===\n"
            f"  global_rollout_B={global_rollout_batch} ({args.prompts_per_step}x{args.group_size}), "
            f"local_rollout_B={local_rollout_batch}, train_B={args.train_batch_size}, "
            f"T={args.train_seq_len}, P={args.prefill_len}, G={args.max_new_tokens}, max_hours={args.max_hours}",
            flush=True,
        )

    wb_run = None
    if is_main and wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name="stage4_grpo_csp",
            id=args.wandb_run_id,
            resume="allow",
            dir=args.wandb_dir,
            config={**vars(args), "world_size": world_size},
        )
        print(f"[W&B] Stage 4 GRPO URL: {wb_run.url}", flush=True)

    policy, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    policy.cfg.grad_checkpoint = args.grad_checkpoint_every > 0
    policy.cfg.grad_checkpoint_every = args.grad_checkpoint_every
    ref_model, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    ref_model = ref_model.to(torch.bfloat16).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    broadcast_model(policy, world_size)
    broadcast_model(ref_model, world_size)

    small_b = min(16, local_rollout_batch // 2) if local_rollout_batch >= 16 else None
    generator = BatchedTPUGenerator(
        policy,
        device=device,
        batch_size=local_rollout_batch,
        prefill_len=args.prefill_len,
        max_new_tokens=args.max_new_tokens,
        eos_ids=(tok.eot_id, tok.im_end_id),
        pad_id=tok.pad_id,
        small_batch_size=small_b,
    )

    params = [p for p in policy.parameters() if p.requires_grad]
    for p in params:
        p.grad = torch.zeros_like(p.data)
    lr_t = torch.tensor(args.lr, device=device, dtype=torch.float32)
    clip_t = torch.tensor(args.grad_clip, device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(params, lr=lr_t, betas=(0.9, 0.95), weight_decay=0.01, capturable=True)

    def _zero_grads():
        for p in params:
            p.grad.zero_()

    def _clip_grads(cmax):
        if world_size > 1:
            coalesced_all_reduce_grads(params, world_size, average=False, use_bf16=True)
        sq = torch.zeros((), device=cmax.device, dtype=torch.float32)
        for p in params:
            sq = sq + p.grad.float().pow(2).sum()
        gn = torch.sqrt(sq + 1e-12)
        coef = torch.clamp(cmax / (gn + 1e-6), max=1.0)
        for p in params:
            p.grad.mul_(coef)
        return gn

    compiled_zero = torch.compile(_zero_grads, backend="tpu", dynamic=False)
    compiled_clip = torch.compile(_clip_grads, backend="tpu", dynamic=False)
    compiled_opt_step = torch.compile(opt.step, backend="tpu", dynamic=False)

    lp_chunks = max(1, int(args.lp_chunks))
    assert (args.train_batch_size * args.train_seq_len) % lp_chunks == 0, (
        f"train_B*T ({args.train_batch_size * args.train_seq_len}) must be divisible by lp_chunks ({lp_chunks})"
    )
    grpo_n_chunk = (args.train_batch_size * args.train_seq_len) // lp_chunks
    compiled_policy_hidden = torch.compile(policy.forward_hidden, backend="tpu", dynamic=False)
    compiled_ref_hidden = torch.compile(ref_model.forward_hidden, backend="tpu", dynamic=False)
    compiled_lp_chunk = torch.compile(lp_one_chunk, backend="tpu", dynamic=False)
    grpo_c_idxs = [torch.tensor(i, device=device, dtype=torch.int32) for i in range(lp_chunks)]

    @torch.no_grad()
    def _compute_lp(hidden_fn, mdl, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            h = hidden_fn(xb)
        h_3d = h.to(torch.bfloat16).reshape(lp_chunks, grpo_n_chunk, mdl.cfg.d_model)
        t_2d = yb.clamp(min=0).reshape(lp_chunks, grpo_n_chunk)
        w_bf16 = mdl.output_weight.detach().to(torch.bfloat16)
        lp_2d = torch.empty((lp_chunks, grpo_n_chunk), device=device, dtype=torch.float32)
        for ci in grpo_c_idxs:
            compiled_lp_chunk(h_3d, t_2d, ci, w_bf16, lp_2d)
        return lp_2d.view(xb.shape[0], xb.shape[1])

    compiled_policy_lp = lambda x, y: _compute_lp(compiled_policy_hidden, policy, x, y)
    compiled_ref_lp = lambda x, y: _compute_lp(compiled_ref_hidden, ref_model, x, y)

    @torch.no_grad()
    def _grpo_one_chunk(h_3d, t_2d, old_2d, ref_2d, adv_2d, w_2d, c_idx, w_bf16, w_grad, dx_3d, pg_acc, kl_acc):
        grpo_one_chunk_fwd_bwd(
            h_3d, t_2d, old_2d, ref_2d, adv_2d, w_2d, c_idx, w_bf16, w_grad, dx_3d, pg_acc, kl_acc,
            clip_eps=args.clip_eps,
            clip_eps_high=args.clip_eps_high,
            kl_beta=args.kl_beta,
        )

    compiled_grpo_chunk = torch.compile(_grpo_one_chunk, backend="tpu", dynamic=False)

    # Balanced non-Sudoku CSP curriculum (dense + sparse 9x9 grid_set_ops + futoshiki + kenken + graph_coloring!)
    step_plan = [
        "grid_set_ops", "grid_set_ops", "grid_set_ops", "grid_set_ops",
        "grid_set_ops_sparse", "grid_set_ops_sparse", "grid_set_ops_sparse", "grid_set_ops_sparse",
        "futoshiki", "futoshiki",
        "kenken", "kenken",
        "graph_coloring", "graph_coloring",
        "skyscrapers",
        "minesweeper",
    ]

    # Strictly disjoint held-out non-Sudoku CSP validation suite (160 episodes, 20 per chip!)
    val_specs = []
    for k in range(32):
        val_specs.append({"family": "grid_set_ops", "seed": 90_000_000 + k, "difficulty": "medium"})
    for k in range(32):
        val_specs.append({"family": "grid_set_ops_sparse", "seed": 96_000_000 + k, "difficulty": "medium"})
    for k in range(24):
        val_specs.append({"family": "futoshiki", "seed": 91_000_000 + k, "difficulty": "medium"})
    for k in range(24):
        val_specs.append({"family": "kenken", "seed": 92_000_000 + k, "difficulty": "medium"})
    for k in range(24):
        val_specs.append({"family": "graph_coloring", "seed": 93_000_000 + k, "difficulty": "medium"})
    for k in range(12):
        val_specs.append({"family": "skyscrapers", "seed": 94_000_000 + k, "difficulty": "medium"})
    for k in range(12):
        val_specs.append({"family": "minesweeper", "seed": 95_000_000 + k, "difficulty": "medium"})

    def run_val_eval(step_num: int) -> Tuple[float, float]:
        policy.eval()
        local_val = val_specs[rank::world_size]
        _, lv_rews, lv_infos = run_csp_rollouts(
            generator, tok, local_val, max_new_tokens=args.max_new_tokens, temperature=0.0
        ) if local_val else ([], [], [])
        if world_size > 1:
            gathered = [None] * world_size
            dist.all_gather_object(gathered, (lv_rews, lv_infos))
            v_rews = [r for g in gathered for r in g[0]]
            v_infos = [inf for g in gathered for inf in g[1]]
        else:
            v_rews, v_infos = lv_rews, lv_infos
        acc = float(np.mean([inf["correct"] for inf in v_infos])) if v_infos else 0.0
        mr = float(np.mean(v_rews)) if v_rews else 0.0
        if is_main:
            by_env: Dict[str, List[float]] = {}
            for inf in v_infos:
                by_env.setdefault(inf["env"], []).append(inf["correct"])
            env_sum = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env.items())}
            print(f"[stage4_grpo VAL] step={step_num} | csp_acc={acc*100:.1f}% | mean_r={mr:.3f} | by_env={env_sum}", flush=True)
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps({"stage": "stage4_grpo", "event": "val", "step": step_num, "val_acc": round(acc, 4), "val_mean_r": round(mr, 4), "by_env": env_sum}) + "\n")
            if wb_run is not None:
                wb_run.log({"val_rl/csp_acc": acc, "val_rl/mean_reward": mr, **{f"val_rl/{k}": v for k, v in env_sum.items()}}, step=step_num)
        return acc, mr

    best_val_acc, best_val_r = run_val_eval(0)
    if is_main:
        save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": 0, "val_acc": best_val_acc})
    if world_size > 1:
        dist.barrier()

    t_start = time.time()
    warmup_steps = min(10, max(5, int(0.05 * args.grpo_steps)))
    reward_hist: List[float] = []
    last_step = 0

    for step in range(args.grpo_steps):
        last_step = step + 1
        if args.ref_refresh_every > 0 and step > 0 and step % args.ref_refresh_every == 0:
            with torch.no_grad():
                for rp, pp in zip(ref_model.parameters(), policy.parameters()):
                    rp.copy_(pp.data.to(torch.bfloat16))
            if is_main:
                print(f"[stage4_grpo] Step {step}: Refreshed ref_model anchor.", flush=True)

        t_step = time.time()
        all_specs = [
            {
                "family": step_plan[i % len(step_plan)],
                "seed": rng.randint(10_000_000, 80_000_000),
                "difficulty": rng.choice(["easy", "medium"]),
            }
            for i in range(args.prompts_per_step)
        ]
        local_specs = all_specs[rank::world_size]
        local_n = len(local_specs)
        expanded = [sp for sp in local_specs for _ in range(args.group_size)]

        policy.eval()
        states, rewards, infos = run_csp_rollouts(
            generator, tok, expanded, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p
        ) if expanded else ([], [], [])
        t_rollout = time.time() - t_step

        local_mixed = 0
        xs, ys, ms, advs = [], [], [], []
        if local_n > 0:
            r_arr = np.array(rewards, dtype=np.float32).reshape(local_n, args.group_size)
            c_arr = np.array([float(inf["correct"]) for inf in infos], dtype=np.float32).reshape(local_n, args.group_size)
            adv_mat = np.zeros_like(r_arr, dtype=np.float32)
            for p_idx in range(local_n):
                gc = c_arr[p_idx]
                gr = r_arr[p_idx]
                # Dynamic sampling: mixed solve/fail groups, OR high reward variance on partial progress
                if (gc.max() >= 0.5 and gc.min() < 0.5) or (float(gr.std()) > 0.12):
                    local_mixed += 1
                    score = gc + 0.25 * gr if (gc.max() >= 0.5 and gc.min() < 0.5) else gr
                    mu, sd = float(score.mean()), float(score.std())
                    if sd > 1e-4:
                        adv_mat[p_idx] = np.clip((score - mu) / (sd + 1e-4), -1.5, 1.5)
            for st, adv in zip(states, adv_mat.reshape(-1)):
                if abs(float(adv)) < 1e-5:
                    continue
                built = build_trajectory_tensor(tok, st, max_seq_len=args.train_seq_len)
                if built is None:
                    continue
                xs.append(built[0])
                ys.append(built[1])
                ms.append(built[2])
                advs.append(float(adv))

        local_active = len(xs)
        if world_size > 1:
            g_t = torch.tensor([local_active, local_mixed], device=device, dtype=torch.int32)
            dist.all_reduce(g_t, op=dist.ReduceOp.SUM)
            n_active, mixed_groups = int(g_t[0].item()), int(g_t[1].item())
            g_meta = [None] * world_size
            dist.all_gather_object(g_meta, (rewards, infos))
            all_rewards = [r for g in g_meta for r in g[0]]
            all_infos = [inf for g in g_meta for inf in g[1]]
        else:
            n_active, mixed_groups = local_active, local_mixed
            all_rewards, all_infos = rewards, infos

        mean_r = float(np.mean(all_rewards)) if all_rewards else 0.0
        reward_hist.append(mean_r)
        moving_r = float(np.mean(reward_hist[-20:]))

        if n_active < 2:
            if is_main:
                print(f"[stage4_grpo] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} | active={n_active} (skipped) | roll={t_rollout:.1f}s", flush=True)
            continue

        n_pad = (-local_active) % args.train_batch_size if local_active > 0 else 0
        n_use = local_active + n_pad
        if n_pad > 0:
            zx = np.full(args.train_seq_len, tok.eot_id, dtype=np.int64)
            zy = np.zeros(args.train_seq_len, dtype=np.int64)
            zm = np.zeros(args.train_seq_len, dtype=np.float32)
            for _ in range(n_pad):
                xs.append(zx); ys.append(zy); ms.append(zm); advs.append(0.0)

        total_active_trajs = torch.tensor(float(n_active), device=device, dtype=torch.float32)
        if n_use > 0:
            X_all = torch.from_numpy(np.stack(xs))
            Y_all = torch.from_numpy(np.stack(ys))
            M_all = torch.from_numpy(np.stack(ms))
            A_all = torch.tensor(advs, dtype=torch.float32)
            policy.eval()
            old_lps, ref_lps = [], []
            with torch.no_grad():
                for i in range(0, n_use, args.train_batch_size):
                    xb = X_all[i : i + args.train_batch_size].to(device)
                    yb = Y_all[i : i + args.train_batch_size].to(device)
                    with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                        old_lps.append(compiled_policy_lp(xb, yb).detach().cpu())
                        ref_lps.append(compiled_ref_lp(xb, yb).detach().cpu())
            OLD_LP_all = torch.cat(old_lps, dim=0)
            REF_LP_all = torch.cat(ref_lps, dim=0)

        lr_mult = (step + 1) / warmup_steps if step < warmup_steps else 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, args.grpo_steps - warmup_steps)))
        lr_t.fill_(args.lr * lr_mult)

        policy.train()
        n_mb = n_use // args.train_batch_size if n_use > 0 else 0
        total_pg, total_kl = 0.0, 0.0
        compiled_zero()
        if n_mb > 0:
            perm = torch.randperm(n_use)
            for mb in range(n_mb):
                idx = perm[mb * args.train_batch_size : (mb + 1) * args.train_batch_size]
                xb = X_all[idx].to(device)
                yb = Y_all[idx].to(device)
                mb_m = M_all[idx].to(device)
                mb_a = A_all[idx].to(device).unsqueeze(1)
                old_lp = OLD_LP_all[idx].to(device)
                ref_lp = REF_LP_all[idx].to(device)

                traj_toks = mb_m.sum(dim=1)
                traj_active = (traj_toks > 0.5).float()
                denom = traj_toks.clamp(min=1.0)
                tok_weight = (mb_m / denom.unsqueeze(1)) * traj_active.unsqueeze(1) / total_active_trajs

                with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                    h = compiled_policy_hidden(xb)
                with torch.no_grad():
                    h_3d = h.detach().to(torch.bfloat16).reshape(lp_chunks, grpo_n_chunk, policy.cfg.d_model)
                    t_2d = yb.clamp(min=0).reshape(lp_chunks, grpo_n_chunk)
                    old_2d = old_lp.float().reshape(lp_chunks, grpo_n_chunk)
                    ref_2d = ref_lp.float().reshape(lp_chunks, grpo_n_chunk)
                    adv_2d = mb_a.expand_as(yb).float().reshape(lp_chunks, grpo_n_chunk)
                    w_2d = tok_weight.float().reshape(lp_chunks, grpo_n_chunk)
                    w_bf16 = policy.output_weight.detach().to(torch.bfloat16)
                    dx_3d = torch.empty((lp_chunks, grpo_n_chunk, policy.cfg.d_model), device=device, dtype=h.dtype)
                    pg_loss = torch.zeros((), device=device, dtype=torch.float32)
                    kl_loss = torch.zeros((), device=device, dtype=torch.float32)
                    for ci in grpo_c_idxs:
                        compiled_grpo_chunk(
                            h_3d, t_2d, old_2d, ref_2d, adv_2d, w_2d, ci,
                            w_bf16, policy.output_weight.grad, dx_3d, pg_loss, kl_loss,
                        )
                h.backward(dx_3d.reshape_as(h))
                total_pg += pg_loss.item()
                total_kl += kl_loss.item()

        gn = compiled_clip(clip_t)
        compiled_opt_step()
        torch.accelerator.synchronize()
        last_gn = gn.item()

        if world_size > 1:
            ls = torch.tensor([total_pg, total_kl], device=device, dtype=torch.float32)
            dist.all_reduce(ls, op=dist.ReduceOp.SUM)
            total_pg, total_kl = float(ls[0].item()), float(ls[1].item())

        dt_step = time.time() - t_step
        if is_main:
            by_env: Dict[str, List[float]] = {}
            for inf in all_infos:
                by_env.setdefault(inf["env"], []).append(inf["correct"])
            acc_sum = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env.items())}
            rec = {
                "stage": "stage4_grpo",
                "step": step + 1,
                "mean_reward": round(mean_r, 4),
                "moving_reward": round(moving_r, 4),
                "mixed_groups": mixed_groups,
                "active_trajs": n_active,
                "pg_loss": round(total_pg, 4),
                "kl": round(total_kl, 4),
                "grad_norm": round(last_gn, 3),
                "acc": acc_sum,
                "rollout_s": round(t_rollout, 1),
                "step_s": round(dt_step, 1),
                "elapsed_min": round((time.time() - t_start) / 60.0, 1),
            }
            print(
                f"[stage4_grpo] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} (ma={moving_r:.3f}) | "
                f"kl={total_kl:.4f} | gn={last_gn:.2f} | mix={mixed_groups}/{args.prompts_per_step} act={n_active}/{global_rollout_batch} | "
                f"acc={acc_sum} | roll={t_rollout:.1f}s tot={dt_step:.1f}s | {rec['elapsed_min']:.1f}m",
                flush=True,
            )
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            if wb_run is not None:
                wb_run.log({
                    "rl/mean_reward": rec["mean_reward"],
                    "rl/moving_reward": rec["moving_reward"],
                    "rl/pg_loss": rec["pg_loss"],
                    "rl/kl": rec["kl"],
                    "rl/grad_norm": rec["grad_norm"],
                    "rl/active_trajs": n_active,
                    "perf/rollout_sec": t_rollout,
                    "perf/step_sec": dt_step,
                    **{f"rl_train/{k}": v for k, v in acc_sum.items()},
                }, step=step + 1)

        if (step + 1) % args.eval_every == 0:
            va, vr = run_val_eval(step + 1)
            if is_main and ((va > best_val_acc) or (va == best_val_acc and vr >= best_val_r)):
                best_val_acc, best_val_r = va, vr
                save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": step + 1, "val_acc": va, "val_r": vr})
                print(f"[stage4_grpo] Saved new best.pt (val_acc={va*100:.1f}%)", flush=True)
            if world_size > 1:
                dist.barrier()

        if (step + 1) % args.save_every == 0:
            if is_main:
                save_checkpoint(policy, os.path.join(args.out_dir, "latest.pt"), extra={"step": step + 1})
            if world_size > 1:
                dist.barrier()

        stop_flag = torch.tensor([1 if (time.time() - t_start) / 3600.0 >= args.max_hours else 0], device=device, dtype=torch.int32)
        if world_size > 1:
            dist.broadcast(stop_flag, src=0)
        if stop_flag.item() > 0:
            if is_main:
                print(f"[stage4_grpo] Reached max_hours={args.max_hours}h at step {step+1}. Stopping.", flush=True)
            break

    final_acc, final_r = run_val_eval(last_step)
    if is_main:
        save_checkpoint(policy, os.path.join(args.out_dir, "final.pt"), extra={"step": last_step, "val_acc": final_acc})
        if final_acc >= best_val_acc:
            save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": last_step, "val_acc": final_acc})
        print(f"=== Stage 4 GRPO Complete | best_val_csp_acc={max(best_val_acc, final_acc)*100:.1f}% ===", flush=True)
    if world_size > 1:
        dist.barrier()
    cleanup_distributed(world_size)
    if is_main and wb_run is not None:
        try:
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
