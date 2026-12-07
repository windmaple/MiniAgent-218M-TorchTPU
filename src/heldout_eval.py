#!/usr/bin/env python3
"""Strictly Held-Out 3-Domain Zero-Shot Benchmark Suite (Sudoku + Wordle + FrozenLake).

NEVER used in any training stage! Evaluates checkpoints on 9 sub-suites across 3 domains:
  Domain 1 — Sudoku (Zero Sudoku in training):
    1. sudoku_4x4_play         (64 games, 7 blanks, full interactive play)
    2. sudoku_6x6_play         (64 games, 10 blanks, full interactive play)
    3. sudoku_9x9_play_easy    (40 games, 10 blanks, full interactive play)
    4. sudoku_9x9_deduce_med   (96 puzzles, 36 blanks, 1-turn exact first deduction)
  Domain 2 — Wordle (Zero Wordle in training; strictly disjoint 5-letter target words):
    5. wordle_play             (64 games, standard 6-guess NYT-style Wordle)
    6. wordle_midgame          (64 games, 2 opening clues revealed, solve in 4 guesses)
  Domain 3 — FrozenLake (Zero FrozenLake in training; Gymnasium S/F/H/G rules):
    7. frozenlake_4x4_det      (64 maps, 4x4 deterministic, max 16 steps)
    8. frozenlake_8x8_det      (64 maps, 8x8 deterministic, max 28 steps)
    9. frozenlake_4x4_slippery (64 maps, 4x4 stochastic is_slippery=True, max 24 steps)

Supports 8-chip parallel evaluation via `python src/launch_tpu.py src/heldout_eval.py ...`!
"""
import argparse
from collections import deque
import json
import os
import random
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

from generation import BatchedTPUGenerator
from model import load_checkpoint
from sudoku_eval import HeldOutSudokuEnv, SUDOKU_TOOL_SCHEMA
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tpu_dist import cleanup_distributed, init_tpu_distributed
from word_lists import load_wordlists


# ============================================================
# Held-Out Wordle Environment (Standard NYT Duplicate-Aware Rules)
# ============================================================

WORDLE_TOOL_SCHEMA = [
    {
        "name": "guess",
        "description": "Submit a valid 5-letter English word guess in Wordle.",
        "parameters": {
            "type": "object",
            "properties": {
                "word": {"type": "string", "description": "A valid 5-letter English word"},
            },
            "required": ["word"],
        },
    }
]


def score_wordle(secret: str, guess: str) -> List[str]:
    """Exact NYT Wordle scoring: GREEN (exact), YELLOW (present elsewhere), GRAY (absent)."""
    res = ["GRAY"] * 5
    rem: Dict[str, int] = {}
    for i in range(5):
        if guess[i] == secret[i]:
            res[i] = "GREEN"
        else:
            rem[secret[i]] = rem.get(secret[i], 0) + 1
    for i in range(5):
        if res[i] == "GREEN":
            continue
        ch = guess[i]
        if rem.get(ch, 0) > 0:
            res[i] = "YELLOW"
            rem[ch] -= 1
    return res


class HeldOutWordleEnv:
    tool_schema = WORDLE_TOOL_SCHEMA

    def __init__(self, seed: int, midgame: bool = False):
        self.rng = random.Random(seed)
        self.midgame = midgame
        wl = load_wordlists()
        targets = wl["wordle_eval_targets"]
        self.valid_guesses: Set[str] = {w.upper() for w in wl["wordle_valid_guesses"]}
        # Deterministic indexing across the 300 strictly held-out targets
        idx = (seed * 2654435761) % len(targets)
        self.secret = targets[idx].upper()
        self.max_guesses = 6
        self.history: List[Tuple[str, List[str]]] = []
        self.valid_moves = 0
        self.invalid_moves = 0
        self.consistent_moves = 0
        self.guesses_used = 0
        self.solved = False

        if midgame:
            # Pre-play 2 diverse standard opening guesses (guaranteed != secret)
            opener_pairs = [
                ("SLATE", "CHOIR"),
                ("CRANE", "TOILS"),
                ("ADIEU", "SPORT"),
                ("STARE", "MOULD"),
                ("TRACE", "LIONS"),
            ]
            pair = self.rng.choice(opener_pairs)
            for op in pair:
                if op != self.secret:
                    fb = score_wordle(self.secret, op)
                    self.history.append((op, fb))
                    self.guesses_used += 1

    def _is_consistent_with_history(self, cand: str) -> bool:
        for g, fb in self.history:
            if score_wordle(cand, g) != fb:
                return False
        return True

    def _fmt_history(self) -> str:
        if not self.history:
            return "None yet."
        lines = []
        for idx, (g, fb) in enumerate(self.history, 1):
            slots = " ".join(f"{i+1}:{g[i]}={fb[i]}" for i in range(5))
            lines.append(f"Guess {idx}: {g} -> [{slots}]")
        return "\n".join(lines)

    def prompt_messages(self) -> List[Dict[str, str]]:
        sys_msg = (
            "You are a sharp Wordle deduction agent. In <think>...</think>, maintain an explicit constraint ledger "
            "(GREEN confirmed positions, YELLOW required letters & forbidden positions, GRAY excluded letters), "
            "spell out your candidate 5-letter English word letter-by-letter (1..5) to verify every constraint, "
            "and call `guess(word=...)`."
        )
        rem = self.max_guesses - self.guesses_used
        if self.midgame:
            user_msg = (
                f"Solve this 5-letter Wordle puzzle in the remaining {rem} guesses.\n"
                f"Rules: GREEN = right letter & position; YELLOW = letter in word, wrong position; GRAY = letter not in word (respecting duplicates).\n\n"
                f"Previous guesses & feedback:\n{self._fmt_history()}\n\n"
                f"Call `guess(word)` with a valid 5-letter English word."
            )
        else:
            user_msg = (
                f"Play and solve this 5-letter Wordle puzzle in at most {self.max_guesses} guesses.\n"
                f"Rules: Each guess must be a valid 5-letter English word. Feedback per slot (1..5): "
                f"GREEN = right letter & spot; YELLOW = letter in word, wrong spot; GRAY = not in word.\n\n"
                f"Submit your first guess using `guess(word)`."
            )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        w = str(args.get("word", "")).strip().upper()
        if len(w) != 5 or not w.isalpha():
            self.invalid_moves += 1
            return {"ok": False, "error": "Guess must be a 5-letter alphabetic English word."}, False
        if w not in self.valid_guesses:
            self.invalid_moves += 1
            return {"ok": False, "error": f"'{w}' is not a valid 5-letter English word. Try another valid word."}, False

        if self._is_consistent_with_history(w):
            self.consistent_moves += 1
        self.valid_moves += 1
        self.guesses_used += 1
        fb = score_wordle(self.secret, w)
        self.history.append((w, fb))
        self.solved = (w == self.secret)
        slots = [f"{i+1}:{w[i]}={fb[i]}" for i in range(5)]
        resp = {
            "ok": True,
            "word": w,
            "feedback": slots,
            "guesses_left": max(0, self.max_guesses - self.guesses_used),
            "solved": self.solved,
        }
        return resp, self.solved


# ============================================================
# Held-Out FrozenLake Environment (Standard Gymnasium S/F/H/G Rules)
# ============================================================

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


def _fl_optimal_slippery_val(grid: List[List[str]]) -> float:
    n = len(grid)
    V = {(r, c): (1.0 if (r, c) == (n - 1, n - 1) else 0.0) for r in range(n) for c in range(n)}
    for _ in range(120):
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
                        q += (1.0 / 3.0) * 0.99 * V[(nr, nc)]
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
                if _fl_optimal_slippery_val(grid) < 0.72:
                    continue
            self.grid = grid
            self.opt_dist = d
            break
        else:
            # Standard classic 4x4 / 8x8 fallback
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
            f"Legend: 'P'=You (start 'S' at [0, 0]), 'F'=Frozen safe tile, 'H'=Hole (FATAL!), 'G'=Goal at [{self.n-1}, {self.n-1}].\n"
            f"{phys}\n\n"
            f"Map:\n{self.fmt_map(show_player=True)}\n\n"
            f"Reach 'G' at [{self.n-1}, {self.n-1}] without falling into any 'H'. Call `move(direction)` for your next move."
        )
        return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]

    def step(self, args: Dict[str, Any]) -> Tuple[Dict[str, Any], bool]:
        d = str(args.get("direction", "")).strip().lower()
        if d not in FL_DELTAS:
            self.invalid_moves += 1
            return {"ok": False, "error": f"Invalid direction '{d}'; use 'up', 'down', 'left', or 'right'."}, False

        self.valid_moves += 1
        actual_d = d
        if self.is_slippery:
            # Deterministic seeded transition per (episode seed, step_count) for fair cross-model eval
            step_rng = random.Random(self.seed * 100003 + self.step_count * 997 + 17)
            idx = FL_CYC.index(d)
            actual_d = step_rng.choice([FL_CYC[idx], FL_CYC[(idx - 1) % 4], FL_CYC[(idx + 1) % 4]])
        self.step_count += 1

        dr, dc = FL_DELTAS[actual_d]
        nr, nc = self.pos[0] + dr, self.pos[1] + dc
        if 0 <= nr < self.n and 0 <= nc < self.n:
            self.pos = (nr, nc)

        tile = self.grid[self.pos[0]][self.pos[1]]
        if tile == "H":
            self.fell = True
            return {
                "ok": True,
                "pos": list(self.pos),
                "actual_move": actual_d,
                "tile": "H",
                "failed": True,
                "reason": "Fell into a Hole (H)!",
                "solved": False,
            }, False
        if tile == "G":
            self.solved = True
            return {"ok": True, "pos": list(self.pos), "actual_move": actual_d, "tile": "G", "solved": True}, True

        resp: Dict[str, Any] = {
            "ok": True,
            "pos": list(self.pos),
            "tile": tile,
            "solved": False,
        }
        if self.is_slippery:
            resp["actual_move"] = actual_d
            resp["slipped"] = (actual_d != d)
        return resp, False


# ============================================================
# Parallel 8-Chip Evaluators
# ============================================================

def _gather_recs(local_recs: List[dict], world_size: int) -> List[dict]:
    if world_size > 1:
        gathered = [None] * world_size
        dist.all_gather_object(gathered, local_recs)
        return [r for g in gathered for r in g]
    return local_recs


def eval_sudoku(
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
    states = [{"env": e, "messages": e.prompt_messages(), "done": False, "solved": False, "format_ok": 0, "turns": 0, "turn_toks": []} for e in envs]

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = [tok.encode(tok.format_chat(states[i]["messages"], tools=SUDOKU_TOOL_SCHEMA, add_generation_prompt=True)) for i in active]
        gens = generator.generate_many(prompts, max_new_tokens=max_new_tokens, temperature=0.0)
        for i, g_ids in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(len(g_ids))
            clean = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            txt = tok.decode(clean, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": txt})
            calls, _ = parse_tool_calls(txt)
            calls = [c for c in calls if c.get("name") == "place"]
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

    all_recs = _gather_recs([
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "cell_acc": st["env"].exact_moves / max(1, st["env"].n_blanks),
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "exact_first_move": 1.0 if st["env"].exact_moves >= 1 else 0.0,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ], world_size)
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
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
    }


def eval_wordle(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    n_games: int,
    base_seed: int,
    midgame: bool,
    max_new_tokens: int,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    local_indices = list(range(rank, n_games, world_size))
    envs = [HeldOutWordleEnv(seed=base_seed + i, midgame=midgame) for i in local_indices]
    states = [{"env": e, "messages": e.prompt_messages(), "done": False, "solved": False, "format_ok": 0, "turns": 0, "turn_toks": []} for e in envs]

    max_turns = 9  # Up to 6 valid guesses + 3 invalid retries
    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = [tok.encode(tok.format_chat(states[i]["messages"], tools=WORDLE_TOOL_SCHEMA, add_generation_prompt=True)) for i in active]
        gens = generator.generate_many(prompts, max_new_tokens=max_new_tokens, temperature=0.0)
        for i, g_ids in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(len(g_ids))
            clean = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            txt = tok.decode(clean, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": txt})
            calls, _ = parse_tool_calls(txt)
            calls = [c for c in calls if c.get("name") == "guess"]
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            resp, solved = st["env"].step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": f"<tool_response>\n{json.dumps(resp, ensure_ascii=False)}\n</tool_response>"})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].guesses_used >= st["env"].max_guesses or st["env"].invalid_moves >= 3:
                st["done"] = True

    all_recs = _gather_recs([
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "guesses_used": st["env"].guesses_used,
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "consistent_moves": st["env"].consistent_moves,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ], world_size)
    tot_v = sum(r["valid_moves"] for r in all_recs)
    tot_inv = sum(r["invalid_moves"] for r in all_recs)
    tot_cons = sum(r["consistent_moves"] for r in all_recs)
    solved_g = [r["guesses_used"] for r in all_recs if r["solved"] > 0.5]
    toks_all = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "avg_guesses_solved": round(float(np.mean(solved_g)), 2) if solved_g else 0.0,
        "valid_word_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "consistent_guess_rate_pct": round(tot_cons / max(1, tot_v) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
    }


def eval_frozenlake(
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
) -> Dict[str, float]:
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
            # Keep initial map (sys + user) + latest 14 turns so even 28-turn 8x8 episodes never lose the map!
            if len(msgs) > 30:
                msgs = msgs[:2] + msgs[-28:]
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

    all_recs = _gather_recs([
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "fell": 1.0 if st["env"].fell else 0.0,
            "steps": st["env"].step_count,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ], world_size)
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
    parser.add_argument("--max_seq_len", type=int, default=3072)
    parser.add_argument("--prefill_len", type=int, default=2688)
    parser.add_argument("--max_new_tokens", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    # Ensure wordlists are built cleanly on rank 0 before all ranks read
    if is_main:
        load_wordlists()
    if world_size > 1:
        dist.barrier()
    load_wordlists()

    tok = MiniAgentTokenizer()
    model, _ = load_checkpoint(args.ckpt, device, max_seq_len=args.max_seq_len)
    model.eval()

    generator = BatchedTPUGenerator(
        model,
        device=device,
        batch_size=args.batch_size,
        prefill_len=args.prefill_len,
        max_new_tokens=args.max_new_tokens,
        small_batch_size=min(8, args.batch_size // 2) if args.batch_size >= 8 else None,
    )

    t0 = time.time()
    results: Dict[str, Any] = {"label": args.label, "ckpt": args.ckpt}

    # Domain 1: Sudoku
    for name, br, bc, n_puz, n_blk, seed, mturns in [
        ("sudoku_4x4_play", 2, 2, 64, 7, 10000, 12),
        ("sudoku_6x6_play", 2, 3, 64, 10, 20000, 16),
        ("sudoku_9x9_play_easy", 3, 3, 40, 10, 30000, 16),
        ("sudoku_9x9_deduce_med", 3, 3, 96, 36, 40000, 1),
    ]:
        res = eval_sudoku(generator, tok, br, bc, n_puz, n_blk, seed, mturns, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[HELDOUT | {args.label}] {name:24s}: {res}", flush=True)

    # Domain 2: Wordle
    for name, n_g, seed, mid in [
        ("wordle_play", 64, 50000, False),
        ("wordle_midgame", 64, 60000, True),
    ]:
        res = eval_wordle(generator, tok, n_g, seed, mid, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[HELDOUT | {args.label}] {name:24s}: {res}", flush=True)

    # Domain 3: FrozenLake
    for name, ng, n_g, seed, slip, mturns in [
        ("frozenlake_4x4_det", 4, 64, 70000, False, 16),
        ("frozenlake_8x8_det", 8, 64, 80000, False, 28),
        ("frozenlake_4x4_slippery", 4, 64, 90000, True, 24),
    ]:
        res = eval_frozenlake(generator, tok, ng, n_g, seed, slip, mturns, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[HELDOUT | {args.label}] {name:24s}: {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[HELDOUT | {args.label}] Saved all 9 sub-suites to {args.out_json} ({results['elapsed_sec']}s)", flush=True)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
