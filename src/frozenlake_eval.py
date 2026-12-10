#!/usr/bin/env python3
"""Strictly Held-Out FrozenLake Zero-Shot Evaluation Suite (NEVER used during training!).

Evaluates checkpoints across 3 held-out Gymnasium-style FrozenLake benchmarks:
  1. frozenlake_4x4_det      (64 maps, 4x4 deterministic, seed 70000, max 16 turns)
  2. frozenlake_8x8_det      (64 maps, 8x8 deterministic, seed 80000, max 28 turns)
  3. frozenlake_4x4_slippery (64 maps, 4x4 stochastic is_slippery=True, seed 90000, max 24 turns)

Uses identical seeds, board generator, and physics to eval_gemma4_frozenlake.py!
"""
import argparse
from collections import deque
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

from generation import BatchedTPUGenerator
from model import load_checkpoint
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tpu_dist import cleanup_distributed, init_tpu_distributed


FROZENLAKE_TOOL_SCHEMA = [
    {
        "name": "move",
        "description": "Move one step on the FrozenLake grid ('up', 'down', 'left', or 'right').",
        "parameters": {
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            },
            "required": ["direction"],
        },
    }
]

FL_DELTAS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
FL_CYC = ["up", "right", "down", "left"]


def _fl_bfs(grid: List[List[str]]) -> Optional[int]:
    n = len(grid)
    q = deque([((0, 0), 0)])
    seen = {(0, 0)}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == (n - 1, n - 1):
            return d
        for dr, dc in FL_DELTAS.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] != "H" and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))
    return None


def _fl_optimal_slippery_val(grid: List[List[str]], gamma: float = 0.99, iters: int = 120) -> float:
    n = len(grid)
    V = {(r, c): (1.0 if (r, c) == (n - 1, n - 1) else 0.0) for r in range(n) for c in range(n)}
    for _ in range(iters):
        newV = dict(V)
        for r in range(n):
            for c in range(n):
                if (r, c) == (n - 1, n - 1) or grid[r][c] == "H":
                    continue
                best = 0.0
                for d in FL_CYC:
                    idx = FL_CYC.index(d)
                    q = 0.0
                    for act in (FL_CYC[idx], FL_CYC[(idx - 1) % 4], FL_CYC[(idx + 1) % 4]):
                        dr, dc = FL_DELTAS[act]
                        nr, nc = r + dr, c + dc
                        if not (0 <= nr < n and 0 <= nc < n):
                            nr, nc = r, c
                        q += (1.0 / 3.0) * gamma * V[(nr, nc)]
                    if q > best:
                        best = q
                newV[(r, c)] = best
        V = newV
    return V[(0, 0)]


class HeldOutFrozenLakeEnv:
    tool_schema = FROZENLAKE_TOOL_SCHEMA

    def __init__(self, n: int, seed: int, is_slippery: bool = False):
        self.n = n
        self.seed = seed
        self.is_slippery = is_slippery
        self.rng = random.Random(seed)
        hole_prob = 0.22 if n == 4 else 0.20

        for _ in range(200):
            grid = [["F" for _ in range(n)] for _ in range(n)]
            grid[0][0] = "S"
            grid[n - 1][n - 1] = "G"
            for r in range(n):
                for c in range(n):
                    if (r, c) in ((0, 0), (n - 1, n - 1)):
                        continue
                    if self.rng.random() < hole_prob:
                        grid[r][c] = "H"
            d = _fl_bfs(grid)
            if d is None:
                continue
            if is_slippery:
                v_opt = _fl_optimal_slippery_val(grid, gamma=1.0, iters=300) if n >= 8 else _fl_optimal_slippery_val(grid)
                if v_opt < 0.72:
                    continue
            self.grid = grid
            self.opt_dist = d
            break
        else:
            self.grid = [["F" for _ in range(n)] for _ in range(n)]
            self.grid[0][0] = "S"
            self.grid[n - 1][n - 1] = "G"
            if n == 4:
                for r, c in [(1, 1), (1, 3), (2, 3), (3, 0)]:
                    self.grid[r][c] = "H"
            self.opt_dist = _fl_bfs(self.grid) or (2 * (n - 1))

        self.pos = (0, 0)
        self.step_count = 0
        self.valid_moves = 0
        self.invalid_moves = 0
        self.fell = False
        self.solved = False

    def fmt_map(self, show_player: bool = True) -> str:
        header = "    " + " ".join(f"{c:2d}" for c in range(self.n))
        lines = [header]
        for r in range(self.n):
            toks = []
            for c in range(self.n):
                ch = self.grid[r][c]
                if show_player and (r, c) == self.pos:
                    ch = "P" if ch in ("S", "F") else ch
                toks.append(f" {ch}")
            lines.append(f"r{r:<2d} " + " ".join(toks))
        return "\n".join(lines)

    def prompt_messages(self) -> List[Dict[str, str]]:
        if self.is_slippery:
            sys_msg = (
                "You are a risk-aware FrozenLake navigation agent. The ice is SLIPPERY: your chosen direction happens "
                "with 1/3 chance, and perpendicular left/right slips each happen with 1/3 chance (edges keep you in place). "
                "In <think>...</think>, check all 3 possible outcomes (intended + perpendiculars) to avoid falling into Holes 'H', "
                "re-plan from your actual reported position, and call `move(direction)`."
            )
            phys = "Physics: SLIPPERY (1/3 intended, 1/3 perpendicular left, 1/3 perpendicular right; grid edges keep you in place)."
        else:
            sys_msg = (
                "You are a precise FrozenLake navigation agent. In <think>...</think>, track your current (row, col), "
                "check adjacent tiles on the map to avoid Holes 'H', trace a safe shortest path to Goal 'G', "
                "and call `move(direction)`."
            )
            phys = "Physics: Deterministic (moving into an outer edge keeps you in place)."

        user_msg = (
            f"FrozenLake {self.n}x{self.n} (0-indexed rows r0..r{self.n-1}, cols 0..{self.n-1}).\n"
            f"Legend: 'P'=Player (Start 'S' at [0, 0]), 'F'=Frozen safe ice, 'H'=Hole (FATAL!), 'G'=Goal at [{self.n-1}, {self.n-1}].\n"
            f"{phys}\n\n"
            f"Map:\n{self.fmt_map(show_player=True)}\n\n"
            f"Reach Goal 'G' at [{self.n-1}, {self.n-1}] without falling into any Hole 'H'. Call `move(direction)`."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        d = str(args.get("direction", "")).strip().lower()
        if d not in FL_DELTAS:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Invalid direction '{d}'. Must be 'up', 'down', 'left', or 'right'."}, False

        if self.is_slippery:
            idx = FL_CYC.index(d)
            actual_d = self.rng.choice([FL_CYC[idx], FL_CYC[(idx - 1) % 4], FL_CYC[(idx + 1) % 4]])
        else:
            actual_d = d

        dr, dc = FL_DELTAS[actual_d]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if not (0 <= nr < self.n and 0 <= nc < self.n):
            nr, nc = self.pos

        self.pos = (nr, nc)
        self.step_count += 1
        self.valid_moves += 1
        tile = self.grid[nr][nc]

        if tile == "H":
            self.fell = True
            return {"ok": True, "pos": [nr, nc], "actual_move": actual_d, "tile": "H", "failed": True, "reason": "Fell into a Hole (H)!", "solved": False}, False
        if tile == "G":
            self.solved = True
            return {"ok": True, "pos": [nr, nc], "actual_move": actual_d, "tile": "G", "solved": True}, True

        resp: Dict[str, Any] = {"ok": True, "pos": [nr, nc], "tile": tile, "solved": False}
        if self.is_slippery:
            resp["actual_move"] = actual_d
            resp["slipped"] = (actual_d != d)
        return resp, False


def eval_frozenlake_suite(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    n_grid: int,
    n_games: int,
    base_seed: int,
    is_slippery: bool,
    max_turns: int,
    max_new_tokens: int,
    rank: int,
    world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_games, world_size))
    envs = [HeldOutFrozenLakeEnv(n=n_grid, seed=base_seed + i, is_slippery=is_slippery) for i in local_indices]
    states = [{"env": e, "messages": e.prompt_messages(), "done": False, "solved": False, "format_ok": 0, "turns": 0, "turn_toks": []} for e in envs]

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = []
        for i in active:
            msgs = states[i]["messages"]
            if len(msgs) > 16:
                msgs = msgs[:2] + msgs[-14:]
            prompts.append(tok.encode(tok.format_chat(msgs, tools=FROZENLAKE_TOOL_SCHEMA, add_generation_prompt=True)))
        gens = generator.generate_many(prompts, max_new_tokens=max_new_tokens, temperature=0.0)
        for i, g_ids in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(len(g_ids))
            clean = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            txt = tok.decode(clean, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": txt})
            calls, _ = parse_tool_calls(txt)
            calls = [c for c in calls if c.get("name") == "move"]
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            resp, solved = st["env"].step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].fell or st["env"].invalid_moves >= 4:
                st["done"] = True

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "fell": 1.0 if st["env"].fell else 0.0,
            "steps": st["env"].step_count,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ]
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_recs)
        all_recs = [r for g in gathered for r in g]
    else:
        all_recs = local_recs

    solved_steps = [r["steps"] for r in all_recs if r["solved"] > 0.5]
    toks_all = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "hole_fall_rate_pct": round(float(np.mean([r["fell"] for r in all_recs])) * 100.0, 2),
        "avg_steps_solved": round(float(np.mean(solved_steps)), 2) if solved_steps else 0.0,
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--prefill_len", type=int, default=1664)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--only_suites", type=str, default="", help="Comma-separated suite names to run (merges into existing out_json)")
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    tok = MiniAgentTokenizer()
    model, _ = load_checkpoint(args.ckpt, device, max_seq_len=2048)
    model.eval()

    generator = BatchedTPUGenerator(
        model, device=device, batch_size=args.batch_size,
        prefill_len=args.prefill_len, max_new_tokens=args.max_new_tokens,
        small_batch_size=min(8, args.batch_size // 2) if args.batch_size >= 8 else None,
    )

    t0 = time.time()
    results: Dict[str, Any] = {"label": args.label, "ckpt": args.ckpt}
    if args.only_suites and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    only_set = {s.strip() for s in args.only_suites.split(",") if s.strip()}
    suites = [
        ("frozenlake_4x4_det", 4, 64, 70000, False, 16),
        ("frozenlake_8x8_det", 8, 64, 80000, False, 28),
        ("frozenlake_4x4_slippery", 4, 64, 90000, True, 24),
        ("frozenlake_8x8_slippery", 8, 64, 100000, True, 64),
    ]
    for name, ng, n_g, seed, slip, mturns in suites:
        if only_set and name not in only_set:
            continue
        res = eval_frozenlake_suite(generator, tok, ng, n_g, seed, slip, mturns, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[FROZENLAKE EVAL | {args.label}] {name:24s}: {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[FROZENLAKE EVAL | {args.label}] Saved to {args.out_json}", flush=True)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
