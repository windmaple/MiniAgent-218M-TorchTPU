import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

try:
    import wandb
except ImportError:
    wandb = None

from benchmark_envs import (
    ALFWorldRegistry,
    BFCLRegistry,
    CountdownRegistry,
    MBPPRegistry,
    RG_TASKS,
    ReasoningGymRegistry,
)
from benchmark_rollout import build_trajectory_tensor, run_benchmark_rollouts
from generation import BatchedTPUGenerator
from model import load_checkpoint, save_checkpoint
from tokenizer_utils import MiniAgentTokenizer
from tpu_dist import (
    broadcast_model,
    cleanup_distributed,
    coalesced_all_reduce_grads,
    init_tpu_distributed,
    query_tpu_telemetry,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--rl_prompts", type=str, default=os.path.expanduser("~/data/miniagent/data/rl/rl_prompts.jsonl"))
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/miniagent/checkpoints/stage4_grpo"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/miniagent/logs/stage4_grpo.jsonl"))
    parser.add_argument("--grpo_steps", type=int, default=450)
    parser.add_argument("--prompts_per_step", type=int, default=16)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--train_batch_size", type=int, default=16)
    parser.add_argument("--train_seq_len", type=int, default=1536)
    parser.add_argument("--prefill_len", type=int, default=1152)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.90)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=8.0e-6)
    parser.add_argument("--kl_beta", type=float, default=0.04)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--clip_eps_high", type=float, default=0.28)
    parser.add_argument("--neg_adv_clip", type=float, default=-0.5)
    parser.add_argument("--ref_refresh_every", type=int, default=100)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--eval_every", type=int, default=25)
    parser.add_argument("--save_every", type=int, default=50)
    parser.add_argument("--max_hours", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--wandb_project", type=str, default="miniagent-218m-torchtpu")
    parser.add_argument("--wandb_group", type=str, default="miniagent-218m-v2")
    parser.add_argument("--wandb_run_id", type=str, default="miniagent218m_v2_stage4_grpo")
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

    # Pre-warm all official benchmark registries cleanly before training loop
    aw_train_n = len(ALFWorldRegistry.get_games("train"))
    aw_val_n = len(ALFWorldRegistry.get_games("valid_seen"))
    bfcl_train_n = len(BFCLRegistry.get_split("train"))
    bfcl_val_n = len(BFCLRegistry.get_split("val"))
    mbpp_train_n = len(MBPPRegistry.get_split("train"))
    mbpp_val_n = len(MBPPRegistry.get_split("validation"))
    cd_train_n = len(CountdownRegistry.get_split("train"))
    cd_val_n = len(CountdownRegistry.get_split("val"))
    for rt in RG_TASKS:
        ReasoningGymRegistry.get_dataset(rt, "train")
        ReasoningGymRegistry.get_dataset(rt, "val")

    # Load GSM8K train math & real single-turn tool/abstention pools (strictly disjoint from BFCL & GSM8K test!)
    all_math, single_pool = [], []
    with open(args.rl_prompts) as f:
        for line in f:
            rec = json.loads(line)
            if rec["task_type"] == "math":
                all_math.append({"kind": "gsm8k_math", **rec})
            elif rec["task_type"] == "single_tool":
                single_pool.append({"kind": "single_tool", **rec})
    rng.shuffle(all_math)
    rng.shuffle(single_pool)
    # Hold out 10 GSM8K train-pool prompts exclusively for RL val (GSM8K test stays 100% unseen until Stage 5!)
    math_val_pool = all_math[:10]
    math_train_pool = all_math[10:]

    aw_all_train = ALFWorldRegistry.get_games("train")
    # Exclude 25-38 step pick_two_obj games during 16-turn RL training (val/test keep 100% of ALL 6 families untouched!)
    aw_order = [i for i, gf in enumerate(aw_all_train) if "pick_two_obj" not in gf]
    aw_train_n = len(aw_order)
    bfcl_order = list(range(bfcl_train_n))
    mbpp_order = list(range(mbpp_train_n))
    cd_order = list(range(cd_train_n))
    rng.shuffle(aw_order)
    rng.shuffle(bfcl_order)
    rng.shuffle(mbpp_order)
    rng.shuffle(cd_order)

    bench_list = ["alfworld", "bfcl_multi_turn", "mbpp_sandbox", "countdown", "reasoning_gym", "gsm8k_math", "single_tool"]
    local_prompts_max = (args.prompts_per_step + world_size - 1) // world_size
    local_rollout_batch = local_prompts_max * args.group_size
    global_rollout_batch = args.prompts_per_step * args.group_size
    if is_main:
        print(
            f"=== Stage 4 Pure On-Policy Standard-Benchmark DAPO-GRPO RL (chips={world_size}) ===\n"
            f"  Benchmarks: ALFWorld({aw_train_n} tr / {aw_val_n} vs), BFCL-v4-MT({bfcl_train_n} tr / {bfcl_val_n} val), "
            f"MBPP({mbpp_train_n} tr / {mbpp_val_n} val), Countdown({cd_train_n} tr / {cd_val_n} val), "
            f"Reasoning-Gym(4x4000 tr), GSM8K({len(math_train_pool)} tr), SingleTool({len(single_pool)} tr)\n"
            f"  Shape: global_rollout_B={global_rollout_batch} ({args.prompts_per_step}x{args.group_size}), "
            f"local_rollout_B={local_rollout_batch}, train_B={args.train_batch_size}, T={args.train_seq_len}, P={args.prefill_len}, G={args.max_new_tokens}",
            flush=True,
        )

    wb_run = None
    if is_main and wandb is not None and args.wandb_project:
        os.makedirs(os.path.expanduser("~/data/miniagent/wandb"), exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name="stage4_grpo_benchmarks",
            id=args.wandb_run_id,
            resume="allow",
            dir=os.path.expanduser("~/data/miniagent/wandb"),
            config={**vars(args), "world_size": world_size, "benchmarks": bench_list, "rg_tasks": RG_TASKS},
        )
        print(f"[W&B] Stage 4 GRPO URL: {wb_run.url}", flush=True)

    policy, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    ref_model, _ = load_checkpoint(args.init_from, device, max_seq_len=2048)
    ref_model = ref_model.to(torch.bfloat16).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    broadcast_model(policy, world_size)
    broadcast_model(ref_model, world_size)

    rollout_batch = global_rollout_batch
    small_bucket_b = min(32, local_rollout_batch // 2) if local_rollout_batch >= 16 else None
    generator = BatchedTPUGenerator(
        policy,
        device=device,
        batch_size=local_rollout_batch,
        prefill_len=args.prefill_len,
        max_new_tokens=args.max_new_tokens,
        small_batch_size=small_bucket_b,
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
    compiled_policy_lp = torch.compile(
        lambda x, y: policy.compute_per_token_logprobs(x, y, chunks=lp_chunks), backend="tpu", dynamic=False
    )
    compiled_ref_lp = torch.compile(
        lambda x, y: ref_model.compute_per_token_logprobs(x, y, chunks=lp_chunks), backend="tpu", dynamic=False
    )

    # Balanced 16-prompt standard-benchmark curriculum per GRPO step (rollout_B = 16 x 8 = 128!)
    cursors = {"aw": 0, "bfcl": 0, "mbpp": 0, "cd": 0, "rg": 0, "rg_idx": 0, "math": 0, "single": 0}
    step_plan = [
        "alfworld", "alfworld", "alfworld",
        "bfcl_multi_turn", "bfcl_multi_turn", "bfcl_multi_turn",
        "mbpp_sandbox", "mbpp_sandbox",
        "countdown", "countdown",
        "reasoning_gym", "reasoning_gym",
        "gsm8k_math", "gsm8k_math",
        "single_tool", "single_tool",
    ]

    def sample_episode_specs(n_prompts: int) -> List[dict]:
        specs = []
        for i in range(n_prompts):
            slot = step_plan[i % len(step_plan)]
            if slot == "alfworld":
                idx = aw_order[cursors["aw"] % aw_train_n]
                cursors["aw"] += 1
                specs.append({"kind": "alfworld", "split": "train", "idx": idx, "max_turns": 16})
            elif slot == "bfcl_multi_turn":
                idx = bfcl_order[cursors["bfcl"] % bfcl_train_n]
                cursors["bfcl"] += 1
                specs.append({"kind": "bfcl_multi_turn", "split": "train", "idx": idx, "max_turns": 10})
            elif slot == "mbpp_sandbox":
                idx = mbpp_order[cursors["mbpp"] % mbpp_train_n]
                cursors["mbpp"] += 1
                specs.append({"kind": "mbpp_sandbox", "split": "train", "idx": idx})
            elif slot == "countdown":
                idx = cd_order[cursors["cd"] % cd_train_n]
                cursors["cd"] += 1
                specs.append({"kind": "countdown", "split": "train", "idx": idx})
            elif slot == "reasoning_gym":
                rt = RG_TASKS[cursors["rg"] % len(RG_TASKS)]
                ridx = cursors["rg_idx"]
                cursors["rg"] += 1
                if cursors["rg"] % len(RG_TASKS) == 0:
                    cursors["rg_idx"] += 1
                specs.append({"kind": "reasoning_gym", "rg_task": rt, "split": "train", "idx": ridx})
            elif slot == "gsm8k_math":
                specs.append(dict(math_train_pool[cursors["math"] % len(math_train_pool)]))
                cursors["math"] += 1
            else:
                specs.append(dict(single_pool[cursors["single"] % len(single_pool)]))
                cursors["single"] += 1
        return specs

    # 110-episode strictly held-out standard-benchmark validation suite (fits in 1 rollout_B=128 TPU batch!)
    val_specs: List[dict] = []
    val_specs.extend({"kind": "alfworld", "split": "valid_seen", "idx": k, "max_turns": 16} for k in range(min(20, aw_val_n)))
    val_specs.extend({"kind": "bfcl_multi_turn", "split": "val", "idx": k, "max_turns": 10} for k in range(min(20, bfcl_val_n)))
    val_specs.extend({"kind": "mbpp_sandbox", "split": "validation", "idx": k} for k in range(min(20, mbpp_val_n)))
    val_specs.extend({"kind": "countdown", "split": "val", "idx": k} for k in range(min(20, cd_val_n)))
    for rt in RG_TASKS:
        val_specs.extend({"kind": "reasoning_gym", "rg_task": rt, "split": "val", "idx": k} for k in range(5))
    val_specs.extend(dict(m) for m in math_val_pool[:10])
    if is_main:
        print(f"Built held-out RL validation suite: {len(val_specs)} episodes (sharded across {world_size} chips)", flush=True)

    def run_val_eval(step_num: int) -> Tuple[float, float]:
        policy.eval()
        local_val_specs = val_specs[rank::world_size]
        if local_val_specs:
            lv_states, lv_rews, lv_infos = run_benchmark_rollouts(
                generator, tok, local_val_specs, max_new_tokens=args.max_new_tokens, temperature=0.0
            )
        else:
            lv_states, lv_rews, lv_infos = [], [], []

        local_samples = []
        for st, r, inf in list(zip(lv_states, lv_rews, lv_infos))[:: max(1, 6 // max(1, world_size))]:
            local_samples.append((
                inf["env"],
                round(float(r), 3),
                inf["correct"],
                len(st["assistant_texts"]),
                st["messages"][0]["content"][:220],
                (st["assistant_texts"][-1] if st["assistant_texts"] else "")[:400],
            ))

        if world_size > 1:
            gathered = [None] * world_size
            dist.all_gather_object(gathered, (lv_rews, lv_infos, local_samples))
            v_rews = [r for g in gathered for r in g[0]]
            v_infos = [inf for g in gathered for inf in g[1]]
            all_samples = [s for g in gathered for s in g[2]]
        else:
            v_rews, v_infos, all_samples = lv_rews, lv_infos, local_samples

        overall_acc = float(np.mean([inf["correct"] for inf in v_infos])) if v_infos else 0.0
        mean_r = float(np.mean(v_rews)) if v_rews else 0.0

        if is_main:
            by_env: Dict[str, List[float]] = {}
            by_env_r: Dict[str, List[float]] = {}
            for inf, rv in zip(v_infos, v_rews):
                by_env.setdefault(inf["env"], []).append(inf["correct"])
                by_env_r.setdefault(inf["env"], []).append(rv)
            env_summary = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env.items())}
            env_rew_summary = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env_r.items())}
            print(
                f"[stage4_grpo VAL] step={step_num} | bench_acc={overall_acc*100:.1f}% | mean_r={mean_r:.3f} | "
                f"acc={env_summary} | rew={env_rew_summary}",
                flush=True,
            )
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps({
                    "stage": "stage4_grpo",
                    "event": "val",
                    "step": step_num,
                    "val_env_acc": round(overall_acc, 4),
                    "val_mean_r": round(mean_r, 4),
                    "by_env": env_summary,
                    "by_env_rew": env_rew_summary,
                }) + "\n")
            if wb_run is not None:
                wb_log = {"val_rl/overall_acc": overall_acc, "val_rl/mean_reward": mean_r}
                for k, v in env_summary.items():
                    wb_log[f"val_rl/{k}"] = v
                for k, v in env_rew_summary.items():
                    wb_log[f"val_rl_rew/{k}"] = v
                tbl = wandb.Table(columns=["step", "benchmark", "reward", "correct", "turns", "prompt", "final_response"])
                for env_name, r_val, corr, turns, p_txt, resp_txt in all_samples[:24]:
                    tbl.add_data(step_num, env_name, r_val, corr, turns, p_txt, resp_txt)
                wb_log["val_rl/sample_trajectories"] = tbl
                wb_run.log(wb_log, step=step_num)
        return overall_acc, mean_r

    # Step 0 baseline validation BEFORE any RL updates!
    best_val_acc, best_val_r = run_val_eval(0)
    if is_main:
        save_checkpoint(
            policy,
            os.path.join(args.out_dir, "best.pt"),
            extra={"step": 0, "val_env_acc": best_val_acc, "val_mean_r": best_val_r, "moving_reward": 0.0},
        )
    if world_size > 1:
        dist.barrier()

    t_start = time.time()
    reward_hist: List[float] = []
    warmup_steps = min(10, max(5, int(0.05 * args.grpo_steps)))
    moving_r = 0.0
    last_step = 0

    for step in range(args.grpo_steps):
        last_step = step + 1
        # Periodic ref_model refresh prevents stale KL walls during extended pure on-policy DAPO-GRPO!
        if args.ref_refresh_every > 0 and step > 0 and step % args.ref_refresh_every == 0:
            with torch.no_grad():
                for rp, pp in zip(ref_model.parameters(), policy.parameters()):
                    rp.copy_(pp.data.to(torch.bfloat16))
            if is_main:
                print(f"[stage4_grpo] Step {step}: Refreshed ref_model anchor cleanly!", flush=True)

        t_step = time.time()
        all_base_specs = sample_episode_specs(args.prompts_per_step)
        local_base_specs = all_base_specs[rank::world_size]
        local_n_prompts = len(local_base_specs)
        expanded = [sp for sp in local_base_specs for _ in range(args.group_size)]

        policy.eval()
        if expanded:
            states, rewards, infos = run_benchmark_rollouts(
                generator,
                tok,
                expanded,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        else:
            states, rewards, infos = [], [], []
        t_rollout = time.time() - t_step

        # Verified-Only Pure On-Policy DAPO-GRPO (Dynamic Sampling):
        # Strictly zero out any group where 0/G rollouts succeeded or G/G succeeded.
        local_mixed_groups = 0
        xs, ys, ms, advs = [], [], [], []
        if local_n_prompts > 0:
            rewards_arr = np.array(rewards, dtype=np.float32).reshape(local_n_prompts, args.group_size)
            corrects_arr = np.array([float(inf["correct"]) for inf in infos], dtype=np.float32).reshape(
                local_n_prompts, args.group_size
            )
            advs_mat = np.zeros_like(rewards_arr, dtype=np.float32)
            for p_idx in range(local_n_prompts):
                gc = corrects_arr[p_idx]
                gr = rewards_arr[p_idx]
                has_pass = float(gc.max()) >= 0.5
                has_fail = float(gc.min()) < 0.5
                if has_pass and has_fail:
                    local_mixed_groups += 1
                    ver_r = gc + 0.05 * np.clip(gr - gc, -0.5, 0.5)
                    mu = float(ver_r.mean())
                    sd = float(ver_r.std())
                    if sd > 1e-4:
                        advs_mat[p_idx] = np.clip((ver_r - mu) / (sd + 1e-4), -1.5, 1.5)
            advs_arr = advs_mat.reshape(-1)
            for st, adv in zip(states, advs_arr):
                if abs(float(adv)) < 1e-5:
                    continue
                built = build_trajectory_tensor(tok, st, max_seq_len=args.train_seq_len)
                if built is None:
                    continue
                x_i, y_i, m_i = built
                xs.append(x_i)
                ys.append(y_i)
                ms.append(m_i)
                advs.append(float(adv))

        local_active = len(xs)
        local_turns = [len(s["assistant_texts"]) for s in states]
        if world_size > 1:
            g_active_t = torch.tensor([local_active, local_mixed_groups], device=device, dtype=torch.int32)
            dist.all_reduce(g_active_t, op=dist.ReduceOp.SUM)
            n_active = int(g_active_t[0].item())
            mixed_groups = int(g_active_t[1].item())
            gathered_meta = [None] * world_size
            dist.all_gather_object(gathered_meta, (rewards, infos, local_turns))
            all_rewards = [r for g in gathered_meta for r in g[0]]
            all_infos = [inf for g in gathered_meta for inf in g[1]]
            all_turns = [t for g in gathered_meta for t in g[2]]
        else:
            n_active = local_active
            mixed_groups = local_mixed_groups
            all_rewards = rewards
            all_infos = infos
            all_turns = local_turns

        mean_r = float(np.mean(all_rewards)) if all_rewards else 0.0
        reward_hist.append(mean_r)
        moving_r = float(np.mean(reward_hist[-20:]))

        type_stats: Dict[str, List[float]] = {}
        for inf in all_infos:
            type_stats.setdefault(inf["env"], []).append(inf["correct"])
        acc_summary = {k: round(float(np.mean(v)), 3) for k, v in sorted(type_stats.items())}

        if n_active < 2:
            if is_main:
                print(
                    f"[stage4_grpo] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} | mixed={mixed_groups}/{args.prompts_per_step} active={n_active} (skipped) | roll={t_rollout:.1f}s",
                    flush=True,
                )
            continue

        n_pad = (-local_active) % args.train_batch_size if local_active > 0 else 0
        n_use = local_active + n_pad
        if n_pad > 0:
            zero_x = np.full(args.train_seq_len, tok.eot_id, dtype=np.int64)
            zero_y = np.zeros(args.train_seq_len, dtype=np.int64)
            zero_m = np.zeros(args.train_seq_len, dtype=np.float32)
            for _ in range(n_pad):
                xs.append(zero_x)
                ys.append(zero_y)
                ms.append(zero_m)
                advs.append(0.0)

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

        if step < warmup_steps:
            lr_mult = (step + 1) / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.grpo_steps - warmup_steps)
            lr_mult = 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * prog))
        lr_t.fill_(args.lr * lr_mult)

        policy.train()
        n_mb = n_use // args.train_batch_size if n_use > 0 else 0
        total_pg, total_kl, last_gn = 0.0, 0.0, 0.0

        for _ep in range(args.ppo_epochs):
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
                    denom_tok = traj_toks.clamp(min=1.0)
                    pg_traj = (pg_tok * mb_m).sum(dim=1) / denom_tok
                    kl_traj = (kl_tok * mb_m).sum(dim=1) / denom_tok

                    pg_loss = (pg_traj * traj_active).sum() / total_active_trajs
                    kl_loss = (kl_traj * traj_active).sum() / total_active_trajs
                    loss = pg_loss + args.kl_beta * kl_loss
                    loss.backward()

                    total_pg += pg_loss.item()
                    total_kl += kl_loss.item()

            gn = compiled_clip(clip_t)
            compiled_opt_step()
            torch.accelerator.synchronize()
            last_gn = gn.item()

        if world_size > 1:
            loss_stats = torch.tensor([total_pg, total_kl], device=device, dtype=torch.float32)
            dist.all_reduce(loss_stats, op=dist.ReduceOp.SUM)
            total_pg = float(loss_stats[0].item())
            total_kl = float(loss_stats[1].item())

        dt_step = time.time() - t_step
        if is_main:
            tpu_tel = query_tpu_telemetry() if ((step + 1) % 10 == 0 or step == 0) else {}
            mean_turns = float(np.mean(all_turns)) if all_turns else 0.0
            rec = {
                "stage": "stage4_grpo",
                "step": step + 1,
                "mean_reward": round(mean_r, 4),
                "moving_reward": round(moving_r, 4),
                "mixed_groups": mixed_groups,
                "active_trajs": n_active,
                "mean_turns": round(mean_turns, 2),
                "pg_loss": round(total_pg / args.ppo_epochs, 4),
                "kl": round(total_kl / args.ppo_epochs, 4),
                "grad_norm": round(last_gn, 3),
                "lr": round(args.lr * lr_mult, 7),
                "acc": acc_summary,
                "rollout_s": round(t_rollout, 1),
                "step_s": round(dt_step, 1),
                "elapsed_min": round((time.time() - t_start) / 60.0, 1),
                **tpu_tel,
            }
            print(
                f"[stage4_grpo] step={step+1:3d}/{args.grpo_steps} | r={rec['mean_reward']:.3f} (ma={rec['moving_reward']:.3f}) | "
                f"kl={rec['kl']:.4f} | gn={rec['grad_norm']:.2f} | mix={mixed_groups}/{args.prompts_per_step} act={n_active}/{rollout_batch} | turns={mean_turns:.1f} | "
                f"acc={acc_summary} | roll={t_rollout:.1f}s tot={dt_step:.1f}s | {rec['elapsed_min']:.1f}m",
                flush=True,
            )
            with open(args.log_file, "a") as lf:
                lf.write(json.dumps(rec) + "\n")

            if wb_run is not None:
                wb_metrics = {
                    "rl/mean_reward": rec["mean_reward"],
                    "rl/moving_reward": rec["moving_reward"],
                    "rl/pg_loss": rec["pg_loss"],
                    "rl/kl": rec["kl"],
                    "rl/grad_norm": rec["grad_norm"],
                    "rl/lr": rec["lr"],
                    "rl/active_trajs": n_active,
                    "rl/mean_turns": mean_turns,
                    "perf/rollout_sec": t_rollout,
                    "perf/step_sec": dt_step,
                    **{f"bench_train/{k}": v for k, v in acc_summary.items()},
                    **tpu_tel,
                }
                wb_run.log(wb_metrics, step=step + 1)

        if (step + 1) % args.eval_every == 0:
            val_acc, val_r = run_val_eval(step + 1)
            if is_main and ((val_acc > best_val_acc) or (val_acc == best_val_acc and val_r >= best_val_r)):
                best_val_acc, best_val_r = val_acc, val_r
                save_checkpoint(
                    policy,
                    os.path.join(args.out_dir, "best.pt"),
                    extra={"step": step + 1, "val_env_acc": val_acc, "val_mean_r": val_r, "moving_reward": moving_r},
                )
                print(
                    f"[stage4_grpo] New best checkpoint saved (val_bench_acc={val_acc*100:.1f}%, val_mean_r={val_r:.3f})",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

        if (step + 1) % args.save_every == 0:
            if is_main:
                save_checkpoint(policy, os.path.join(args.out_dir, f"step_{step+1:04d}.pt"), extra={"step": step + 1, "moving_reward": moving_r})
                save_checkpoint(policy, os.path.join(args.out_dir, "latest.pt"), extra={"step": step + 1, "moving_reward": moving_r})
            if world_size > 1:
                dist.barrier()

        stop_flag = torch.tensor(
            [1 if (time.time() - t_start) / 3600.0 >= args.max_hours else 0],
            device=device,
            dtype=torch.int32,
        )
        if world_size > 1:
            dist.broadcast(stop_flag, src=0)
        if stop_flag.item() > 0:
            if is_main:
                print(f"[stage4_grpo] Reached max_hours={args.max_hours}h at step {step+1}. Stopping.", flush=True)
            break

    final_val_acc, final_val_r = run_val_eval(last_step)
    if is_main:
        save_checkpoint(
            policy,
            os.path.join(args.out_dir, "final.pt"),
            extra={"step": last_step, "val_env_acc": final_val_acc, "val_mean_r": final_val_r, "moving_reward": moving_r},
        )
        if (
            (final_val_acc > best_val_acc)
            or (final_val_acc == best_val_acc and final_val_r >= best_val_r)
            or not os.path.exists(os.path.join(args.out_dir, "best.pt"))
        ):
            save_checkpoint(
                policy,
                os.path.join(args.out_dir, "best.pt"),
                extra={"step": last_step, "val_env_acc": final_val_acc, "val_mean_r": final_val_r, "moving_reward": moving_r},
            )
        if wb_run is not None:
            wb_run.finish()
        print(f"=== Stage 4 Standard-Benchmark GRPO Complete | best_val_bench_acc={max(best_val_acc, final_val_acc)*100:.1f}% ===", flush=True)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
