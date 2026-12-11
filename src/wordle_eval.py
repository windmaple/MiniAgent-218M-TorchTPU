#!/usr/bin/env python3
"""Strictly Held-Out Wordle Zero-Shot Evaluation Suite (NEVER used during Stages 1-4!).

Evaluates checkpoints across 2 held-out Wordle benchmarks on the 300 strictly disjoint
`wordle_eval_targets` (never seen in training):
  1. wordle_play    (64 games, full 6-guess play from scratch, seed 50000+)
  2. wordle_midgame (64 games, 4 guesses remaining after 2 standard openers, seed 60000+)

Uses identical seeds, wordlists, and scoring to eval_gemma4_wordle.py.
"""
import argparse
import json
import os
import random
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu

from generation import BatchedTPUGenerator
from model import load_checkpoint
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tpu_dist import cleanup_distributed, init_tpu_distributed
from word_lists import load_wordlists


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


def eval_wordle_suite(
    generator: BatchedTPUGenerator,
    tok: MiniAgentTokenizer,
    n_games: int,
    base_seed: int,
    midgame: bool,
    max_new_tokens: int,
    rank: int,
    world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_games, world_size))
    envs = [HeldOutWordleEnv(seed=base_seed + i, midgame=midgame) for i in local_indices]
    states = [
        {"env": e, "messages": e.prompt_messages(), "done": False, "solved": False, "format_ok": 0, "turns": 0, "turn_toks": []}
        for e in envs
    ]
    max_turns = 8  # allows up to 6 guesses + 2 invalid-word recovery tries

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = [
            tok.encode(tok.format_chat(states[i]["messages"], tools=WORDLE_TOOL_SCHEMA, add_generation_prompt=True))
            for i in active
        ]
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
            elif st["env"].guesses_used >= st["env"].max_guesses or st["env"].invalid_moves >= 4:
                st["done"] = True

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "guesses": st["env"].guesses_used,
            "valid_rate": st["env"].valid_moves / max(1, st["env"].valid_moves + st["env"].invalid_moves),
            "consistent_rate": st["env"].consistent_moves / max(1, st["env"].valid_moves) if st["env"].valid_moves > 0 else 0.0,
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

    solved_g = [r["guesses"] for r in all_recs if r["solved"] > 0.5]
    toks_all = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "avg_guesses_solved": round(float(np.mean(solved_g)), 2) if solved_g else 0.0,
        "valid_word_rate_pct": round(float(np.mean([r["valid_rate"] for r in all_recs])) * 100.0, 2),
        "consistent_guess_rate_pct": round(float(np.mean([r["consistent_rate"] for r in all_recs])) * 100.0, 2),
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
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    tok = MiniAgentTokenizer()
    load_wordlists()
    model, _ = load_checkpoint(args.ckpt, device, max_seq_len=2048)
    model.eval()

    generator = BatchedTPUGenerator(
        model, device=device, batch_size=args.batch_size,
        prefill_len=args.prefill_len, max_new_tokens=args.max_new_tokens,
        small_batch_size=min(8, args.batch_size // 2) if args.batch_size >= 8 else None,
    )

    t0 = time.time()
    results: Dict[str, Any] = {"label": args.label, "ckpt": args.ckpt}
    for name, n_g, seed, mid in [
        ("wordle_play", 64, 50000, False),
        ("wordle_midgame", 64, 60000, True),
    ]:
        res = eval_wordle_suite(generator, tok, n_g, seed, mid, args.max_new_tokens, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[WORDLE EVAL | {args.label}] {name:16s}: {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[WORDLE EVAL | {args.label}] Saved to {args.out_json}", flush=True)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
