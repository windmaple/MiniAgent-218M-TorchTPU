#!/usr/bin/env python3
"""Strictly Held-Out Final Sudoku Evaluation Suite (NEVER used during training!).

Evaluates checkpoints across 4 held-out Sudoku benchmarks (zero-shot transfer):
  1. sudoku_4x4_play:      60 full interactive 4x4 Sudoku games (2x2 boxes, 6..9 blanks)
  2. sudoku_6x6_play:      60 full interactive 6x6 Sudoku games (2x3 boxes, 10..14 blanks)
  3. sudoku_9x9_play_easy: 40 full interactive 9x9 Sudoku games (3x3 boxes, 10..15 blanks)
  4. sudoku_9x9_deduce:   100 single-move 9x9 Medium Sudoku puzzles (30..45 blanks, naked singles)

Supports 8-chip parallel evaluation via `python src/launch_tpu.py src/sudoku_eval.py ...`!
"""
import argparse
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


SUDOKU_TOOL_SCHEMA = [
    {
        "name": "place",
        "description": "Place an integer digit at 1-indexed (row, col) on the Sudoku board.",
        "parameters": {
            "type": "object",
            "properties": {
                "row": {"type": "integer", "description": "1-indexed row number"},
                "col": {"type": "integer", "description": "1-indexed column number"},
                "value": {"type": "integer", "description": "Digit to place in the cell"},
            },
            "required": ["row", "col", "value"],
        },
    }
]


def fmt_board(board: List[List[int]], box_r: int, box_c: int) -> str:
    n = len(board)
    header = "    " + " ".join(f"C{c+1}" for c in range(n))
    lines = [header]
    for r in range(n):
        row_s = " ".join(f"{board[r][c]:2d}" if board[r][c] > 0 else " ." for c in range(n))
        lines.append(f"R{r+1:2d} {row_s}")
    return "\n".join(lines)


def _generate_valid_sudoku(box_r: int, box_c: int, rng: random.Random) -> List[List[int]]:
    """Generate a valid (box_r*box_c) x (box_r*box_c) Sudoku solution via group permutations."""
    n = box_r * box_c

    def pattern(r, c):
        return (box_c * (r % box_r) + r // box_r + c) % n

    r_bands = list(range(box_c))
    c_stacks = list(range(box_r))
    rng.shuffle(r_bands)
    rng.shuffle(c_stacks)
    rows = []
    for rb in r_bands:
        rs = [rb * box_r + i for i in range(box_r)]
        rng.shuffle(rs)
        rows.extend(rs)
    cols = []
    for cs in c_stacks:
        cs_list = [cs * box_c + i for i in range(box_c)]
        rng.shuffle(cs_list)
        cols.extend(cs_list)
    nums = list(range(1, n + 1))
    rng.shuffle(nums)
    return [[nums[pattern(r, c)] for c in cols] for r in rows]


class HeldOutSudokuEnv:
    def __init__(self, box_r: int, box_c: int, n_blanks: int, seed: int):
        self.box_r = box_r
        self.box_c = box_c
        self.n = box_r * box_c
        self.rng = random.Random(seed)
        self.solution = _generate_valid_sudoku(box_r, box_c, self.rng)
        self.board = [row[:] for row in self.solution]

        # Peel cells that remain uniquely forced by row+col+box elimination so puzzles are 100% logically solvable!
        cells = [(r, c) for r in range(self.n) for c in range(self.n)]
        self.rng.shuffle(cells)
        blanked = 0
        for r, c in cells:
            if blanked >= n_blanks:
                break
            saved = self.board[r][c]
            self.board[r][c] = 0
            if len(self.get_candidates(r, c)) == 1:
                blanked += 1
            else:
                self.board[r][c] = saved
        # If we need more blanks (e.g. for 9x9 medium next-move), blank extra cells while keeping >=1 naked single
        if blanked < n_blanks:
            for r, c in cells:
                if blanked >= n_blanks:
                    break
                if self.board[r][c] != 0:
                    saved = self.board[r][c]
                    self.board[r][c] = 0
                    if any(len(self.get_candidates(rr, cc)) == 1 for rr in range(self.n) for cc in range(self.n) if self.board[rr][cc] == 0):
                        blanked += 1
                    else:
                        self.board[r][c] = saved
        self.n_blanks = blanked
        self.valid_moves = 0
        self.invalid_moves = 0
        self.exact_moves = 0

    def get_candidates(self, r: int, c: int) -> List[int]:
        if self.board[r][c] != 0:
            return []
        br = (r // self.box_r) * self.box_r
        bc = (c // self.box_c) * self.box_c
        used = (
            set(self.board[r])
            | {self.board[i][c] for i in range(self.n)}
            | {self.board[br + dr][bc + dc] for dr in range(self.box_r) for dc in range(self.box_c)}
        )
        return [v for v in range(1, self.n + 1) if v not in used]

    def _box_groups_text(self) -> str:
        """Describe the Sudoku boxes explicitly as Groups (consistent with general CSP rule descriptions)."""
        lines = []
        b_idx = 1
        for br in range(0, self.n, self.box_r):
            for bc in range(0, self.n, self.box_c):
                r_range = f"R{br+1}..R{br+self.box_r}"
                c_range = f"C{bc+1}..C{bc+self.box_c}"
                lines.append(f"Box {b_idx}: rows {r_range}, cols {c_range}")
                b_idx += 1
        return "; ".join(lines)

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a precise constraint-satisfaction agent. Reason step-by-step in <think>...</think> "
            "by listing the digits already used in the target cell's Row, Column, and Box, computing the "
            "remaining candidates, and calling the `place` tool to fill one empty cell."
        )
        user_msg = (
            f"Play and solve this {self.n}x{self.n} Sudoku puzzle ({self.box_r}x{self.box_c} boxes).\n"
            f"Rules: Fill every empty cell (.) with a digit from 1 to {self.n} such that:\n"
            f"1. Every row contains 1..{self.n} with no repeats.\n"
            f"2. Every column contains 1..{self.n} with no repeats.\n"
            f"3. Every {self.box_r}x{self.box_c} Box ({self._box_groups_text()}) contains 1..{self.n} with no repeats.\n\n"
            f"Current board:\n{fmt_board(self.board, self.box_r, self.box_c)}\n\n"
            f"Fill one empty cell using the `place` tool."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        try:
            r = int(args["row"]) - 1
            c = int(args["col"]) - 1
            v = int(args["value"])
        except Exception:
            self.invalid_moves += 1
            return {"ok": False, "error": "Invalid arguments; need integers row, col, value."}, False
        if not (0 <= r < self.n and 0 <= c < self.n and 1 <= v <= self.n):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Out of range: 1..{self.n}."}, False
        if self.board[r][c] != 0:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Cell (R{r+1},C{c+1}) is already filled with {self.board[r][c]}."}, False
        if v in self.board[r]:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Row {r+1} already contains {v}."}, False
        if any(self.board[i][c] == v for i in range(self.n)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Column {c+1} already contains {v}."}, False
        br = (r // self.box_r) * self.box_r
        bc = (c // self.box_c) * self.box_c
        if any(self.board[br + dr][bc + dc] == v for dr in range(self.box_r) for dc in range(self.box_c)):
            self.invalid_moves += 1
            return {"ok": False, "error": f"Box containing (R{r+1},C{c+1}) already contains {v}."}, False

        self.board[r][c] = v
        self.valid_moves += 1
        if v == self.solution[r][c]:
            self.exact_moves += 1
        solved = self.is_solved()
        return {"ok": True, "solved": solved, "board": fmt_board(self.board, self.box_r, self.box_c)}, solved

    def is_solved(self) -> bool:
        full = set(range(1, self.n + 1))
        for i in range(self.n):
            if set(self.board[i]) != full or {self.board[r][i] for r in range(self.n)} != full:
                return False
        for br in range(0, self.n, self.box_r):
            for bc in range(0, self.n, self.box_c):
                if {self.board[br + dr][bc + dc] for dr in range(self.box_r) for dc in range(self.box_c)} != full:
                    return False
        return True


def eval_sudoku_suite(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    box_r: int,
    box_c: int,
    n_puzzles: int,
    n_blanks: int,
    base_seed: int,
    max_turns: int,
    max_new_tokens: int,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    local_indices = list(range(rank, n_puzzles, world_size))
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in local_indices]
    states = [
        {
            "env": e,
            "messages": e.prompt_messages(),
            "done": False,
            "solved": False,
            "format_ok": 0,
            "turns": 0,
            "turn_toks": [],
            "truncated_turns": 0,
        }
        for e in envs
    ]

    for turn in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = []
        for i in active:
            msgs = states[i]["messages"]
            if len(msgs) > 14:
                msgs = msgs[:2] + msgs[-12:]
            prompts.append(tok.encode(tok.format_chat(msgs, tools=SUDOKU_TOOL_SCHEMA, add_generation_prompt=True)))
        gens = generator.generate_many(prompts, max_new_tokens=max_new_tokens, temperature=0.0)
        for i, g_ids in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(len(g_ids))
            hit_eos = any(t in (tok.im_end_id, tok.eot_id) for t in g_ids)
            if len(g_ids) >= max_new_tokens and not hit_eos:
                st["truncated_turns"] += 1
            clean = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            txt = tok.decode(clean, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": txt})
            calls, _ = parse_tool_calls(txt)
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            resp, solved = st["env"].step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].invalid_moves >= 4:
                st["done"] = True

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "cell_acc": st["env"].exact_moves / max(1, st["env"].n_blanks),
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "exact_first_move": 1.0 if st["env"].exact_moves >= 1 else 0.0,
            "valid_first_move": 1.0 if st["env"].valid_moves >= 1 else 0.0,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "turn_toks": st["turn_toks"],
            "truncated_turns": st["truncated_turns"],
        }
        for st in states
    ]

    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_recs)
        all_recs = [r for g in gathered for r in g]
    else:
        all_recs = local_recs

    tot_v = sum(r["valid_moves"] for r in all_recs)
    tot_inv = sum(r["invalid_moves"] for r in all_recs)
    toks_all = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "cell_acc_pct": round(float(np.mean([r["cell_acc"] for r in all_recs])) * 100.0, 2),
        "valid_move_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "exact_first_move_pct": round(float(np.mean([r["exact_first_move"] for r in all_recs])) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "truncated_episodes": int(sum(1 for r in all_recs if r["truncated_turns"] > 0)),
        "truncated_turns": int(sum(r["truncated_turns"] for r in all_recs)),
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
        "max_toks_per_turn": int(max(toks_all)) if toks_all else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--prefill_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    tok = MiniAgentTokenizer()
    model, extra = load_checkpoint(args.ckpt, device, max_seq_len=max(2048, args.prefill_len + args.max_new_tokens))
    model.eval()

    generator = BatchedTPUGenerator(
        model,
        device=device,
        batch_size=16,
        prefill_len=args.prefill_len,
        max_new_tokens=args.max_new_tokens,
        eos_ids=(tok.eot_id, tok.im_end_id),
        pad_id=tok.pad_id,
        small_batch_size=8,
    )

    t0 = time.time()
    results = {"label": args.label, "ckpt": args.ckpt}
    suites = [
        ("sudoku_4x4_play", 2, 2, 64, 7, 10000, 12),
        ("sudoku_6x6_play", 2, 3, 64, 10, 20000, 16),
        ("sudoku_9x9_play_easy", 3, 3, 40, 10, 30000, 16),
        ("sudoku_9x9_deduce_med", 3, 3, 96, 36, 40000, 1),
    ]
    for name, br, bc, n_puz, n_blk, seed, mturns in suites:
        res = eval_sudoku_suite(generator, tok, br, bc, n_puz, n_blk, seed, mturns, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[SUDOKU EVAL | {args.label}] {name}: {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[SUDOKU EVAL | {args.label}] Saved to {args.out_json}", flush=True)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
