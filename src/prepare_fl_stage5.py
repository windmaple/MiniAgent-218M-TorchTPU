#!/usr/bin/env python3
"""Stage 5 FrozenLake-Specific SFT Data Preparation (Strictly Disjoint Train/Val Seeds).

Generates exact BFS (deterministic) and exact DP Value-Iteration (slippery) expert
trajectories across all 4 FrozenLake regimes:
  - 4x4 deterministic (10%)
  - 8x8 deterministic (30%)
  - 4x4 slippery      (20%)
  - 8x8 slippery      (40%)

Train seeds: >= 1,000,000 | Val seeds: 500,000..599,999
Held-out test seeds (NEVER touched): 70000..70063, 80000..80063, 90000..90063, 100000..100063.

Uses map-preserving sliding windows (msgs[:2] + msgs[k:k+12]) for long episodes so
all turns (including late turns 15..64 on 8x8 slippery) match frozenlake_eval.py's
exact inference windowing inside T=2048.
"""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from frozenlake_eval import FL_CYC, FL_DELTAS, FROZENLAKE_TOOL_SCHEMA, HeldOutFrozenLakeEnv
from tokenizer_utils import MiniAgentTokenizer

DIRS = ["up", "down", "left", "right"]

STAGE5_WEIGHTS = {
    "fl_4x4_det": 0.10,
    "fl_8x8_det": 0.30,
    "fl_4x4_slippery": 0.20,
    "fl_8x8_slippery": 0.40,
}


def fl_bfs_path(grid: List[List[str]], start: Tuple[int, int]) -> Optional[List[Tuple[str, Tuple[int, int]]]]:
    n = len(grid)
    goal = (n - 1, n - 1)
    q = deque([start])
    parent: Dict[Tuple[int, int], Optional[Tuple[Tuple[int, int], str]]] = {start: None}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            path = []
            cur = goal
            while parent[cur] is not None:
                prev, dname = parent[cur]
                path.append((dname, cur))
                cur = prev
            return list(reversed(path))
        for d in DIRS:
            dr, dc = FL_DELTAS[d]
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "H" and (nr, nc) not in parent:
                parent[(nr, nc)] = ((r, c), d)
                q.append((nr, nc))
    return None


def fl_transitions(n: int, pos: Tuple[int, int], d: str) -> List[Tuple[float, Tuple[int, int], str]]:
    idx = FL_CYC.index(d)
    r, c = pos
    res = []
    for act in (FL_CYC[idx], FL_CYC[(idx - 1) % 4], FL_CYC[(idx + 1) % 4]):
        dr, dc = FL_DELTAS[act]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n):
            nr, nc = r, c
        res.append((1.0 / 3.0, (nr, nc), act))
    return res


def fl_solve_vi(grid: List[List[str]], gamma: float = 0.99, iters: int = 240):
    n = len(grid)
    goal = (n - 1, n - 1)
    V = {(r, c): (1.0 if (r, c) == goal else 0.0) for r in range(n) for c in range(n)}
    pi: Dict[Tuple[int, int], str] = {}
    for _ in range(iters):
        newV = dict(V)
        for r in range(n):
            for c in range(n):
                if (r, c) == goal or grid[r][c] == "H":
                    continue
                best_v = -1.0
                best_d = "down"
                for d in DIRS:
                    q = sum(p * gamma * V[npos] for p, npos, _ in fl_transitions(n, (r, c), d))
                    if q > best_v:
                        best_v = q
                        best_d = d
                newV[(r, c)] = best_v
                pi[(r, c)] = best_d
        V = newV
    return V, pi


def _det_reason(grid: List[List[str]], pos: Tuple[int, int], path: List[Tuple[str, Tuple[int, int]]]) -> str:
    n = len(grid)
    goal = [n - 1, n - 1]
    r, c = pos
    nxt_dir, nxt_pos = path[0]
    checks = []
    safe_dirs = []
    for d in DIRS:
        dr, dc = FL_DELTAS[d]
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n):
            checks.append(f"{d}:EDGE")
        else:
            ch = grid[nr][nc]
            if ch == "H":
                checks.append(f"{d}[{nr},{nc}]=H(FATAL)")
            elif ch == "G":
                checks.append(f"{d}[{nr},{nc}]=G(GOAL)")
                safe_dirs.append(d)
            else:
                checks.append(f"{d}[{nr},{nc}]={ch}(ok)")
                safe_dirs.append(d)
    corridor = "->".join(f"{d}[{p[0]},{p[1]}]={grid[p[0]][p[1]]}" for d, p in path[: min(3, len(path))])
    return (
        f"Pos {list(pos)}->{goal} (solved=false), legend safe='F' fatal='H' goal='G'. "
        f"Adj: {', '.join(checks)}. Safe={safe_dirs}. "
        f"Plan({len(path)}): {corridor}. Pick '{nxt_dir}' to {list(nxt_pos)} (tile='{grid[nxt_pos[0]][nxt_pos[1]]}' != 'H')."
    )


def _slip_reason(grid: List[List[str]], pos: Tuple[int, int], best_d: str, slip_note: str = "") -> str:
    n = len(grid)
    goal = [n - 1, n - 1]
    act_evals = []
    zero_risk = []
    for d in DIRS:
        trans = fl_transitions(n, pos, d)
        n_haz = sum(1 for _, p, _ in trans if grid[p[0]][p[1]] == "H")
        out_s = ",".join(f"{p[0]}{p[1]}:{grid[p[0]][p[1]]}" for _, p, _ in trans)
        tag = "0/3OK" if n_haz == 0 else f"{n_haz}/3HAZ"
        if n_haz == 0:
            zero_risk.append(d)
        act_evals.append(f"{d}({out_s})={tag}")
    prefix = (slip_note + " ") if slip_note else ""
    note = "0/3 safe" if best_d in zero_risk else "max survival"
    return (
        f"{prefix}Pos {list(pos)}->{goal} (solved=false), legend safe='F' fatal='H' goal='G'. "
        f"3-outcomes: {'; '.join(act_evals)}. Safe0={zero_risk}. Pick '{best_d}' ({note})."
    )


def generate_fl_episode(regime: str, seed: int) -> List[Dict[str, str]]:
    if regime == "fl_4x4_det":
        n, slip, max_turns = 4, False, 16
    elif regime == "fl_8x8_det":
        n, slip, max_turns = 8, False, 28
    elif regime == "fl_4x4_slippery":
        n, slip, max_turns = 4, True, 24
    else:
        n, slip, max_turns = 8, True, 64

    env = HeldOutFrozenLakeEnv(n=n, seed=seed, is_slippery=slip)
    pi = fl_solve_vi(env.grid, gamma=0.99, iters=240)[1] if slip else None
    msgs = env.prompt_messages()
    slip_note = ""

    for _ in range(max_turns):
        if slip:
            best_d = pi[env.pos]
            reason = _slip_reason(env.grid, env.pos, best_d, slip_note=slip_note)
        else:
            path = fl_bfs_path(env.grid, env.pos)
            if not path:
                break
            best_d = path[0][0]
            reason = _det_reason(env.grid, env.pos, path)

        asst = f"<think>\n{reason}\n</think>\n<tool_call>\n{json.dumps({'name': 'move', 'arguments': {'direction': best_d}}, ensure_ascii=False)}\n</tool_call>"
        msgs.append({"role": "assistant", "content": asst})
        resp, solved = env.step({"direction": best_d})
        msgs.append({"role": "tool", "content": f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"})

        if solved:
            msgs.append({"role": "assistant", "content": "<think>\nGoal reached and verified (solved=true).\n</think>\nGoal reached!"})
            break
        if env.fell:
            # Discard rare fell trajectories in SFT so supervision stays strictly optimal
            return []
        if slip and resp.get("slipped"):
            slip_note = f"Veered({resp['actual_move']})->at {resp['pos']}."
        else:
            slip_note = ""

    return msgs if len(msgs) >= 4 else []


def _encode_msg_list(tok: MiniAgentTokenizer, msgs: List[Dict[str, str]]) -> Tuple[List[int], List[bool]]:
    ep_ids: List[int] = []
    ep_mask: List[bool] = []
    sys_added = False
    for m in msgs:
        role = m["role"]
        content = m["content"]
        if role == "system" and not sys_added:
            sys_added = True
            content = tok.format_system_prompt(tools=FROZENLAKE_TOOL_SCHEMA, custom_system=content)
        h_ids = tok.encode(f"<|im_start|>{role}\n")
        b_ids = tok.encode(content)
        t_ids = tok.encode("<|im_end|>\n")
        ep_ids.extend(h_ids); ep_mask.extend([False] * len(h_ids))
        ep_ids.extend(b_ids); ep_mask.extend([role == "assistant"] * len(b_ids))
        ep_ids.extend(t_ids); ep_mask.extend([role == "assistant"] * len(t_ids))
    ep_ids.append(tok.eot_id); ep_mask.append(False)
    return ep_ids, ep_mask


def _gen_chunk(args):
    chunk_id, n_episodes, base_seed, seq_len = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = MiniAgentTokenizer()
    eot = tok.eot_id
    rng = random.Random(base_seed + chunk_id * 100_003)

    regimes = list(STAGE5_WEIGHTS.keys())
    probs = [STAGE5_WEIGHTS[r] for r in regimes]

    seqs_x, seqs_y = [], []
    cur_x: List[int] = []
    cur_y: List[int] = []

    for i in range(n_episodes):
        regime = rng.choices(regimes, weights=probs, k=1)[0]
        seed = base_seed + chunk_id * 1_000_000 + i
        msgs = generate_fl_episode(regime, seed)
        if not msgs:
            continue

        # Slice long episodes into map-preserving windows matching frozenlake_eval.py (msgs[:2] + window)
        windows = []
        if len(msgs) <= 16:
            windows.append(msgs)
        else:
            # Consecutive/overlapping 12-message (6-turn) windows after msgs[:2]
            body = msgs[2:]
            step_w = 10  # 5 turns stride (1 turn overlap)
            for start in range(0, len(body), step_w):
                w = msgs[:2] + body[start : start + 12]
                if len(w) >= 4:
                    windows.append(w)
                if start + 12 >= len(body):
                    break

        for w_msgs in windows:
            ep_ids, ep_mask = _encode_msg_list(tok, w_msgs)
            if len(ep_ids) > seq_len + 1:
                keep_head = min(460, seq_len // 3)
                keep_tail = (seq_len + 1) - keep_head
                ep_ids = ep_ids[:keep_head] + ep_ids[-keep_tail:]
                ep_mask = ep_mask[:keep_head] + ep_mask[-keep_tail:]

            x_part = ep_ids[:-1]
            y_part = [tid if m else -100 for tid, m in zip(ep_ids[1:], ep_mask[1:])]
            if len(cur_x) + len(x_part) > seq_len:
                if len(cur_x) >= seq_len // 2:
                    pad_n = seq_len - len(cur_x)
                    seqs_x.append(cur_x + [eot] * pad_n)
                    seqs_y.append(cur_y + [-100] * pad_n)
                cur_x, cur_y = [], []
            cur_x.extend(x_part)
            cur_y.extend(y_part)

    if len(cur_x) >= seq_len // 2:
        pad_n = seq_len - len(cur_x)
        seqs_x.append(cur_x + [eot] * pad_n)
        seqs_y.append(cur_y + [-100] * pad_n)

    return np.asarray(seqs_x, dtype=np.int32), np.asarray(seqs_y, dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/frozenlake_218m/sft_stage5_fl"))
    parser.add_argument("--n_train_episodes", type=int, default=48_000)
    parser.add_argument("--n_val_episodes", type=int, default=1_200)
    parser.add_argument("--seq_len", type=int, default=2048)
    args = parser.parse_args()

    out_dir = os.path.expanduser(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    MiniAgentTokenizer()

    t0 = time.time()
    workers = min(128, max(1, int((os.cpu_count() or 16) * 0.75)))
    per_w = max(1, args.n_train_episodes // workers)
    # Strictly disjoint train seeds (>= 1,000,000) and val seeds (500,000..599,999)
    train_jobs = [(i, per_w, 1_000_000, args.seq_len) for i in range(workers)]
    print(f"[Stage5 FL-SFT] Generating {args.n_train_episodes:,} FrozenLake episodes (disjoint seeds >=1M) across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_gen_chunk, train_jobs))
    train_x = np.concatenate([p[0] for p in parts if len(p[0]) > 0], axis=0)
    train_y = np.concatenate([p[1] for p in parts if len(p[1]) > 0], axis=0)

    val_workers = min(16, workers)
    val_per = max(1, args.n_val_episodes // val_workers)
    val_jobs = [(i, val_per, 500_000, args.seq_len) for i in range(val_workers)]
    with ProcessPoolExecutor(max_workers=val_workers) as ex:
        val_parts = list(ex.map(_gen_chunk, val_jobs))
    val_x = np.concatenate([p[0] for p in val_parts if len(p[0]) > 0], axis=0)
    val_y = np.concatenate([p[1] for p in val_parts if len(p[1]) > 0], axis=0)

    np.save(os.path.join(out_dir, "train_x.npy"), train_x)
    np.save(os.path.join(out_dir, "train_y.npy"), train_y)
    np.save(os.path.join(out_dir, "val_x.npy"), val_x)
    np.save(os.path.join(out_dir, "val_y.npy"), val_y)
    meta = {
        "train_seqs": int(len(train_x)),
        "val_seqs": int(len(val_x)),
        "seq_len": args.seq_len,
        "train_tokens_M": round(train_x.size / 1e6, 2),
        "supervised_ratio": round(float((train_y != -100).mean()), 4),
        "train_seed_min": 1_000_000,
        "val_seed_range": "500000..599999",
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[Stage5 FL-SFT] DONE! {meta}", flush=True)


if __name__ == "__main__":
    main()
