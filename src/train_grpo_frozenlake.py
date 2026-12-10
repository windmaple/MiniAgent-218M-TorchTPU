#!/usr/bin/env python3
"""Stage 5b: FrozenLake-Specific On-Policy Multi-Turn GRPO RL (8x TPU v5e).

Trains directly on all 4 FrozenLake regimes (4x4 det, 8x8 det, 4x4 slippery, 8x8 slippery)
using STRICTLY DISJOINT training seeds (>= 2,000,000) and validation seeds (600,000..699,999).
Held-out test seeds (70000..70063, 80000..80063, 90000..90063, 100000..100063) are NEVER used.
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

from frozenlake_eval import FROZENLAKE_TOOL_SCHEMA, HeldOutFrozenLakeEnv
from generation import BatchedTPUGenerator
from model import load_checkpoint, save_checkpoint
from prepare_fl_stage5 import fl_bfs_path, fl_solve_vi
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    coalesced_all_reduce_grads,
    init_tpu_distributed,
)


def fmt_tool_resp(obj) -> str:
    return f"<tool_response>\n{json.dumps(obj, ensure_ascii=False)}\n</tool_response>"


def _regime_cfg(regime: str) -> Tuple[int, bool, int]:
    if regime == "fl_4x4_det":
        return 4, False, 16
    elif regime == "fl_8x8_det":
        return 8, False, 28
    elif regime == "fl_4x4_slippery":
        return 4, True, 24
    else:
        return 8, True, 48


def run_fl_rollouts(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    specs: List[dict],
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.95,
) -> Tuple[List[dict], List[float], List[dict]]:
    # Cache VI tables per unique (regime, seed) across the group of 8 rollouts
    vi_cache: Dict[Tuple[str, int], Dict[Tuple[int, int], float]] = {}
    states = []
    for sp in specs:
        regime = sp["family"]
        seed = sp["seed"]
        n, slip, mturns = _regime_cfg(regime)
        env = HeldOutFrozenLakeEnv(n=n, seed=seed, is_slippery=slip)
        if slip:
            key = (regime, seed)
            if key not in vi_cache:
                V, _ = fl_solve_vi(env.grid, gamma=0.99, iters=200)
                vi_cache[key] = V
            v_map = vi_cache[key]
            best_v = v_map[(0, 0)]
            best_dist = env.opt_dist
        else:
            v_map = None
            best_v = 0.0
            best_dist = env.opt_dist

        states.append({
            "family": regime,
            "env": env,
            "slip": slip,
            "v_map": v_map,
            "best_v": best_v,
            "best_dist": best_dist,
            "tools": FROZENLAKE_TOOL_SCHEMA,
            "messages": env.prompt_messages(),
            "assistant_texts": [],
            "done": False,
            "solved": False,
            "malformed": 0,
            "max_turns": sp.get("max_turns", mturns),
        })

    max_global_turns = max((st["max_turns"] for st in states), default=0)
    for turn in range(max_global_turns):
        active_idxs = [i for i, st in enumerate(states) if not st["done"] and turn < st["max_turns"]]
        if not active_idxs:
            break

        prompts = []
        for i in active_idxs:
            msgs = states[i]["messages"]
            if len(msgs) > 16:
                msgs = msgs[:2] + msgs[-14:]
            prompts.append(tok.encode(tok.format_chat(msgs, tools=FROZENLAKE_TOOL_SCHEMA, add_generation_prompt=True)))

        gen_lists = generator.generate_many(
            prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
        )

        for idx, g_ids in zip(active_idxs, gen_lists):
            st = states[idx]
            clean_ids = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            text = tok.decode(clean_ids, skip_special_tokens=False).strip()
            st["assistant_texts"].append(text)
            st["messages"].append({"role": "assistant", "content": text})

            calls, bad = parse_tool_calls(text)
            st["malformed"] += bad
            calls = [c for c in calls if c.get("name") == "move"]
            if not calls:
                if turn + 1 >= st["max_turns"] or st["malformed"] >= 2:
                    st["done"] = True
                else:
                    st["messages"].append({
                        "role": "tool",
                        "content": fmt_tool_resp({"ok": False, "error": "No valid move tool_call found."}),
                    })
                    st["malformed"] += 1
                continue

            env = st["env"]
            resp, solved = env.step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif env.fell or env.invalid_moves >= 4:
                st["done"] = True
            else:
                if st["slip"] and st["v_map"] is not None:
                    st["best_v"] = max(st["best_v"], st["v_map"].get(env.pos, 0.0))
                else:
                    rem = fl_bfs_path(env.grid, env.pos)
                    if rem is not None:
                        st["best_dist"] = min(st["best_dist"], len(rem))

    rewards, infos = [], []
    for st in states:
        env = st["env"]
        solved = 1.0 if st["solved"] else 0.0
        if solved > 0.5:
            prog = 1.0
        elif st["slip"] and st["v_map"] is not None:
            base = st["v_map"].get((0, 0), 0.0)
            prog = max(0.0, min(0.85, (st["best_v"] - base) / max(0.05, 1.0 - base)))
        else:
            prog = max(0.0, min(0.90, (env.opt_dist - st["best_dist"]) / max(1, env.opt_dist)))
        fatal_pen = 0.60 if env.fell else 0.0
        pen = fatal_pen + 0.06 * env.invalid_moves + 0.08 * st["malformed"]
        r = solved + 0.35 * prog - pen
        rewards.append(float(r))
        infos.append({
            "env": st["family"],
            "correct": solved,
            "fatal": 1.0 if env.fell else 0.0,
            "turns": len(st["assistant_texts"]),
        })
    return states, rewards, infos


def build_trajectory_tensor(
    tok: MiniAgentTokenizer,
    st: dict,
    max_seq_len: int = 1920,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    msgs = st["messages"]
    ep_ids: List[int] = []
    ep_mask: List[float] = []
    sys_added = False
    head_end_idx = 0
    for m_idx, m in enumerate(msgs):
        role = m["role"]
        content = m["content"]
        if role == "system" and not sys_added:
            sys_added = True
            content = tok.format_system_prompt(tools=FROZENLAKE_TOOL_SCHEMA, custom_system=content)
        h_ids = tok.encode(f"<|im_start|>{role}\n")
        b_ids = tok.encode(content)
        t_ids = tok.encode("<|im_end|>\n")
        ep_ids.extend(h_ids); ep_mask.extend([0.0] * len(h_ids))
        ep_ids.extend(b_ids); ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(b_ids))
        ep_ids.extend(t_ids); ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(t_ids))
        if m_idx == 1:
            head_end_idx = len(ep_ids)

    if len(ep_ids) > max_seq_len + 1:
        keep_head = min(head_end_idx, max_seq_len // 3)
        keep_tail = (max_seq_len + 1) - keep_head
        ep_ids = ep_ids[:keep_head] + ep_ids[-keep_tail:]
        ep_mask = ep_mask[:keep_head] + ep_mask[-keep_tail:]

    x = ep_ids[:-1]
    y = ep_ids[1:]
    m = ep_mask[1:]
    if sum(m) < 4:
        return None
    pad_n = max_seq_len - len(x)
    if pad_n > 0:
        x = x + [tok.eot_id] * pad_n
        y = y + [0] * pad_n
        m = m + [0.0] * pad_n
    return (
        np.asarray(x, dtype=np.int64),
        np.asarray(y, dtype=np.int64),
        np.asarray(m, dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--log_file", type=str, required=True)
    parser.add_argument("--grpo_steps", type=int, default=80)
    parser.add_argument("--prompts_per_step", type=int, default=32)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_batch_size", type=int, default=4)
    parser.add_argument("--train_seq_len", type=int, default=1920)
    parser.add_argument("--prefill_len", type=int, default=1664)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--clip_eps_high", type=float, default=0.28)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--ref_refresh_every", type=int, default=40)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--save_every", type=int, default=20)
    parser.add_argument("--max_hours", type=float, default=2.25)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument("--wandb_project", type=str, default="miniagent-218m-frozenlake-clean")
    parser.add_argument("--wandb_group", type=str, default="miniagent-218m-v5e8")
    parser.add_argument("--wandb_run_id", type=str, default="m218_fl_stage5b_grpo")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/frozenlake_218m/wandb"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0

    if is_main:
        os.makedirs(args.out_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    if world_size > 1:
        dist.barrier()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    tok = MiniAgentTokenizer()

    global_rollout_batch = args.prompts_per_step * args.group_size
    local_rollout_batch = max(1, (args.prompts_per_step // world_size) * args.group_size)
    if is_main:
        print(f"=== Stage 5b FrozenLake-Specific GRPO RL (chips={world_size}) ===", flush=True)
        print(f"  global_rollout_B={global_rollout_batch}, local_rollout_B={local_rollout_batch}, train_B={args.train_batch_size}, max_hours={args.max_hours}", flush=True)

    wb_run = None
    if is_main and wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name="stage5b_fl_grpo",
            id=args.wandb_run_id,
            resume="allow",
            dir=args.wandb_dir,
            config={**vars(args), "world_size": world_size},
        )
        print(f"[W&B] Stage 5b GRPO URL: {wb_run.url}", flush=True)

    policy, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    policy.cfg.grad_checkpoint = True
    policy.cfg.grad_checkpoint_every = 1
    ref_model, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    ref_model = ref_model.to(torch.bfloat16).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    broadcast_model(policy, world_size)
    broadcast_model(ref_model, world_size)

    small_b = min(16, local_rollout_batch // 2) if local_rollout_batch >= 16 else None
    generator = BatchedTPUGenerator(
        policy, device=device, batch_size=local_rollout_batch,
        prefill_len=args.prefill_len, max_new_tokens=args.max_new_tokens, small_batch_size=small_b,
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
    lp_chunks = max(4, args.train_batch_size)
    compiled_policy_lp = torch.compile(lambda x, y: policy.compute_per_token_logprobs(x, y, chunks=lp_chunks), backend="tpu", dynamic=False)
    compiled_ref_lp = torch.compile(lambda x, y: ref_model.compute_per_token_logprobs(x, y, chunks=lp_chunks), backend="tpu", dynamic=False)

    # Focus RL budget on hard FrozenLake regimes: 4x4_det (1/16), 8x8_det (5/16), 4x4_slip (4/16), 8x8_slip (6/16)
    step_plan = [
        "fl_4x4_det",
        "fl_8x8_det", "fl_8x8_det", "fl_8x8_det", "fl_8x8_det", "fl_8x8_det",
        "fl_4x4_slippery", "fl_4x4_slippery", "fl_4x4_slippery", "fl_4x4_slippery",
        "fl_8x8_slippery", "fl_8x8_slippery", "fl_8x8_slippery", "fl_8x8_slippery", "fl_8x8_slippery", "fl_8x8_slippery",
    ]

    # Strictly disjoint validation seeds (600,000..699,999; NEVER overlaps held-out test 70k..100k or train >=2M)
    val_specs = []
    for k in range(16):
        val_specs.append({"family": "fl_4x4_det", "seed": 600_000 + k, "max_turns": 16})
    for k in range(32):
        val_specs.append({"family": "fl_8x8_det", "seed": 610_000 + k, "max_turns": 28})
    for k in range(32):
        val_specs.append({"family": "fl_4x4_slippery", "seed": 620_000 + k, "max_turns": 24})
    for k in range(32):
        val_specs.append({"family": "fl_8x8_slippery", "seed": 630_000 + k, "max_turns": 64})

    def run_val_eval(step_num: int) -> Tuple[float, float]:
        policy.eval()
        local_val = val_specs[rank::world_size]
        _, lv_rews, lv_infos = run_fl_rollouts(
            generator, tok, local_val, max_new_tokens=args.max_new_tokens, temperature=0.0
        ) if local_val else ([], [], [])
        if world_size > 1:
            gathered = [None] * world_size
            dist.all_gather_object(gathered, (lv_rews, lv_infos))
            v_rews = [r for g in gathered for r in g[0]]
            v_infos = [inf for g in gathered for inf in g[1]]
        else:
            v_rews, v_infos = lv_rews, lv_infos
        by_env: Dict[str, List[float]] = {}
        for inf in v_infos:
            by_env.setdefault(inf["env"], []).append(inf["correct"])
        env_sum = {k: round(float(np.mean(v)), 4) for k, v in sorted(by_env.items())}
        macro_acc = float(np.mean(list(env_sum.values()))) if env_sum else 0.0
        mr = float(np.mean(v_rews)) if v_rews else 0.0
        fatal_r = float(np.mean([inf["fatal"] for inf in v_infos])) if v_infos else 0.0
        if is_main:
            print(f"[stage5b_grpo VAL] step={step_num} | fl_macro_acc={macro_acc*100:.1f}% | fatal={fatal_r*100:.1f}% | mean_r={mr:.3f} | by_env={env_sum}", flush=True)
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps({"stage": "stage5b_grpo", "event": "val", "step": step_num, "val_acc": round(macro_acc, 4), "val_fatal": round(fatal_r, 4), "val_mean_r": round(mr, 4), "by_env": env_sum}) + "\n")
            if wb_run is not None:
                wb_run.log({"val_fl/macro_acc": macro_acc, "val_fl/fatal_rate": fatal_r, "val_fl/mean_reward": mr, **{f"val_fl/{k}": v for k, v in env_sum.items()}}, step=step_num)
        return macro_acc, mr

    best_val_acc, best_val_r = run_val_eval(0)
    if is_main:
        save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": 0, "val_acc": best_val_acc})
    if world_size > 1:
        dist.barrier()

    t_start = time.time()
    warmup_steps = min(8, max(4, int(0.08 * args.grpo_steps)))
    reward_hist: List[float] = []
    last_step = 0

    for step in range(args.grpo_steps):
        last_step = step + 1
        if args.ref_refresh_every > 0 and step > 0 and step % args.ref_refresh_every == 0:
            with torch.no_grad():
                for rp, pp in zip(ref_model.parameters(), policy.parameters()):
                    rp.copy_(pp.data.to(torch.bfloat16))
            if is_main:
                print(f"[stage5b_grpo] Step {step}: Refreshed ref_model anchor.", flush=True)

        t_step = time.time()
        all_specs = [
            {"family": step_plan[i % len(step_plan)], "seed": rng.randint(2_000_000, 90_000_000)}
            for i in range(args.prompts_per_step)
        ]
        local_specs = all_specs[rank::world_size]
        local_n = len(local_specs)
        expanded = [sp for sp in local_specs for _ in range(args.group_size)]

        policy.eval()
        states, rewards, infos = run_fl_rollouts(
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
                xs.append(built[0]); ys.append(built[1]); ms.append(built[2]); advs.append(float(adv))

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
                print(f"[stage5b_grpo] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} | active={n_active} (skipped) | roll={t_rollout:.1f}s", flush=True)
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

                with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                    new_lp = compiled_policy_lp(xb, yb)

                log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * mb_a
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps_high) * mb_a
                pg_tok = -torch.minimum(surr1, surr2)
                kl_diff = (ref_lp - new_lp).clamp(-3.0, 3.0)
                kl_tok = torch.exp(kl_diff) - kl_diff - 1.0

                traj_toks = mb_m.sum(dim=1)
                traj_active = (traj_toks > 0.5).float()
                denom = traj_toks.clamp(min=1.0)
                pg_loss = (((pg_tok * mb_m).sum(dim=1) / denom) * traj_active).sum() / total_active_trajs
                kl_loss = (((kl_tok * mb_m).sum(dim=1) / denom) * traj_active).sum() / total_active_trajs
                loss = pg_loss + args.kl_beta * kl_loss
                loss.backward()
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
            fatal_tr = round(float(np.mean([inf["fatal"] for inf in all_infos])), 3) if all_infos else 0.0
            rec = {
                "stage": "stage5b_grpo",
                "step": step + 1,
                "mean_reward": round(mean_r, 4),
                "moving_reward": round(moving_r, 4),
                "fatal_rate": fatal_tr,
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
                f"[stage5b_grpo] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} (ma={moving_r:.3f}) | fatal={fatal_tr:.2f} | "
                f"kl={total_kl:.4f} | gn={last_gn:.2f} | mix={mixed_groups}/{args.prompts_per_step} act={n_active}/{global_rollout_batch} | "
                f"acc={acc_sum} | roll={t_rollout:.1f}s tot={dt_step:.1f}s | {rec['elapsed_min']:.1f}m",
                flush=True,
            )
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps(rec) + "\n")
            if wb_run is not None:
                wb_run.log({
                    "rl_fl/mean_reward": rec["mean_reward"],
                    "rl_fl/moving_reward": rec["moving_reward"],
                    "rl_fl/fatal_rate": fatal_tr,
                    "rl_fl/pg_loss": rec["pg_loss"],
                    "rl_fl/kl": rec["kl"],
                    "rl_fl/grad_norm": rec["grad_norm"],
                    **{f"rl_fl/acc_{k}": v for k, v in acc_sum.items()},
                }, step=step + 1)

        if (step + 1) % args.eval_every == 0:
            vacc, vr = run_val_eval(step + 1)
            if (vacc > best_val_acc) or (vacc == best_val_acc and vr > best_val_r):
                best_val_acc, best_val_r = vacc, vr
                if is_main:
                    save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": step + 1, "val_acc": best_val_acc})
            if world_size > 1:
                dist.barrier()

        if (step + 1) % args.save_every == 0:
            if is_main:
                save_checkpoint(policy, os.path.join(args.out_dir, "latest.pt"), extra={"step": step + 1})
            if world_size > 1:
                dist.barrier()

        elapsed_h = (time.time() - t_start) / 3600.0
        stop_flag = 1 if elapsed_h >= args.max_hours else 0
        if world_size > 1:
            st_t = torch.tensor([stop_flag], device=device, dtype=torch.int32)
            dist.broadcast(st_t, src=0)
            stop_flag = int(st_t.item())
        if stop_flag:
            if is_main:
                print(f"[stage5b_grpo] Reached max_hours={args.max_hours:.2f} at step {step+1}. Finishing.", flush=True)
            break

    vacc, vr = run_val_eval(last_step)
    if (vacc > best_val_acc) or (vacc == best_val_acc and vr > best_val_r):
        best_val_acc, best_val_r = vacc, vr
        if is_main:
            save_checkpoint(policy, os.path.join(args.out_dir, "best.pt"), extra={"step": last_step, "val_acc": best_val_acc})
    if is_main:
        save_checkpoint(policy, os.path.join(args.out_dir, "final.pt"), extra={"step": last_step, "val_acc": vacc})
        print(f"[stage5b_grpo] COMPLETE! best_val_acc={best_val_acc*100:.1f}% | final_val_acc={vacc*100:.1f}%", flush=True)
        if wb_run is not None:
            wb_run.finish()
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
