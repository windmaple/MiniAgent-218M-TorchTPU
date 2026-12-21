#!/usr/bin/env python3
"""Strictly Held-Out 264-Board Sudoku Evaluation Suite (Tunix native VanillaRollout, 8x TPU v5e).

Evaluates any Stage 1-5 Gemma 3 270M checkpoint (HF safetensors or Tunix Orbax) across
the exact 264 held-out Sudoku boards (never seen during training):
  1. sudoku_4x4_play:       64 full interactive 4x4 Sudoku games (2x2 boxes, 7 blanks, seed 10000)
  2. sudoku_6x6_play:       64 full interactive 6x6 Sudoku games (2x3 boxes, 10 blanks, seed 20000)
  3. sudoku_9x9_play_easy:  40 full interactive 9x9 Sudoku games (3x3 boxes, 10 blanks, seed 30000)
  4. sudoku_9x9_deduce_med: 96 single-move 9x9 Medium Sudoku puzzles (36 blanks, seed 40000)
"""
import argparse
import glob
import json
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from csp_envs import fmt_grid, fmt_tool_resp
from tokenizer_utils import (
    EOT_TOKEN,
    IM_END_TOKEN,
    encode_text,
    format_chat,
    load_gemma3_tokenizer,
    parse_tool_calls,
)


def load_tunix_gemma3(ckpt_dir: str, mesh) -> Tuple[Any, Dict[str, Any]]:
    """Load Tunix Gemma 3 270M (BF16) from HF `*.safetensors` or Orbax onto a DP mesh."""
    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from flax import nnx
    from jax.sharding import NamedSharding, PartitionSpec as P
    from tunix.models.gemma3 import model as tunix_gemma3
    from tunix.models.gemma3 import params_safetensors

    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    cfg = tunix_gemma3.ModelConfig.gemma3_270m(
        sharding_config=tunix_gemma3.ShardingConfig.get_default_sharding(is_sampling=True)
    )
    cfg.param_dtype = jnp.bfloat16
    cfg.remat_config = tunix_gemma3.RematConfig.NONE
    if glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        with jax.set_mesh(mesh):
            model = params_safetensors.create_model_from_safe_tensors(
                ckpt_dir, cfg, mesh=mesh, dtype=jnp.bfloat16
            )
        meta_path = os.path.join(ckpt_dir, "maxtext_meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {"source": "hf_safetensors"}
        print(f"[tunix] Loaded HF safetensors from {ckpt_dir}", flush=True)
        return model, meta
    with jax.set_mesh(mesh):
        model = tunix_gemma3.Gemma3(cfg, rngs=nnx.Rngs(0))
        rep = NamedSharding(mesh, P())
        target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, jnp.bfloat16, sharding=rep),
            nnx.to_pure_dict(nnx.state(model, nnx.Param)),
        )
        nnx.update(model, ocp.StandardCheckpointer().restore(ckpt_dir, target))
    meta_path = os.path.join(ckpt_dir, "tunix_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    print(f"[tunix] Loaded Orbax checkpoint from {ckpt_dir} (meta={meta})", flush=True)
    return model, meta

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


def _generate_valid_sudoku(box_r: int, box_c: int, rng: random.Random) -> List[List[int]]:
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
        if blanked < n_blanks:
            for r, c in cells:
                if blanked >= n_blanks:
                    break
                if self.board[r][c] != 0:
                    saved = self.board[r][c]
                    self.board[r][c] = 0
                    if any(
                        len(self.get_candidates(rr, cc)) == 1
                        for rr in range(self.n)
                        for cc in range(self.n)
                        if self.board[rr][cc] == 0
                    ):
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
        lines = []
        b_idx = 1
        for br in range(0, self.n, self.box_r):
            for bc in range(0, self.n, self.box_c):
                lines.append(
                    f"Box {b_idx}: rows R{br+1}..R{br+self.box_r}, cols C{bc+1}..C{bc+self.box_c}"
                )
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
            f"Current board:\n{fmt_grid(self.board)}\n\n"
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
        return {"ok": True, "solved": solved, "board": fmt_grid(self.board)}, solved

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
    rollout,
    tok,
    eos_ids: List[int],
    box_r: int,
    box_c: int,
    n_puzzles: int,
    n_blanks: int,
    base_seed: int,
    max_turns: int,
    prefill_len: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    from tunix.rl.rollout import base_rollout
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in range(n_puzzles)]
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
    rollout_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=max_new_tokens,
        max_prompt_length=prefill_len,
        temperature=0.0,
        top_p=None,
        eos_tokens=eos_ids,
    )
    eos_set = set(eos_ids)

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        prompts = []
        for i in active:
            msgs = states[i]["messages"]
            if len(msgs) > 14:
                msgs = msgs[:2] + msgs[-12:]
            prompts.append(
                encode_text(tok, format_chat(msgs, tools=SUDOKU_TOOL_SCHEMA, add_generation_prompt=True))[-prefill_len:]
            )
        # Pad active prompts up to fixed suite size (multiple of 8 chips) for one single rollout call
        padded = prompts + [prompts[0]] * (n_puzzles - len(prompts))
        out = rollout.generate(None, rollout_cfg, prompt_token_ids=padded)
        gens = [[int(t) for t in np.asarray(toks).tolist()] for toks in out.tokens[: len(active)]]
        for i, g_ids in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(len(g_ids))
            hit_eos = any(t in eos_set for t in g_ids)
            if len(g_ids) >= max_new_tokens and not hit_eos:
                st["truncated_turns"] += 1
            clean = [t for t in g_ids if t not in eos_set]
            txt = tok.decode(clean, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": txt})
            calls, _ = parse_tool_calls(txt)
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            resp, solved = st["env"].step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].invalid_moves >= 4:
                st["done"] = True

    tot_v = sum(st["env"].valid_moves for st in states)
    tot_inv = sum(st["env"].invalid_moves for st in states)
    toks_all = [t for st in states for t in st["turn_toks"]]
    return {
        "n": len(states),
        "solve_rate_pct": round(float(np.mean([1.0 if st["solved"] else 0.0 for st in states])) * 100.0, 2),
        "cell_acc_pct": round(float(np.mean([st["env"].exact_moves / max(1, st["env"].n_blanks) for st in states])) * 100.0, 2),
        "valid_move_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "exact_first_move_pct": round(float(np.mean([1.0 if st["env"].exact_moves >= 1 else 0.0 for st in states])) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([st["format_ok"] / max(1, st["turns"]) for st in states])) * 100.0, 2),
        "truncated_episodes": int(sum(1 for st in states if st["truncated_turns"] > 0)),
        "truncated_turns": int(sum(st["truncated_turns"] for st in states)),
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
        "max_toks_per_turn": int(max(toks_all)) if toks_all else 0,
    }


def main():
    import jax
    from jax.sharding import AxisType
    from tunix.rl.rollout import base_rollout, vanilla_rollout

    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True, help="HF safetensors or Tunix Orbax checkpoint dir")
    parser.add_argument("--label", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--prefill_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    mesh = jax.make_mesh((jax.device_count(), 1), ("fsdp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))
    tok = load_gemma3_tokenizer()
    eos_ids = [tok.convert_tokens_to_ids(EOT_TOKEN), tok.convert_tokens_to_ids(IM_END_TOKEN)]

    model, meta = load_tunix_gemma3(args.ckpt, mesh)
    cache_cfg = base_rollout.CacheConfig(
        cache_size=args.prefill_len + args.max_new_tokens,
        num_layers=18,
        num_kv_heads=1,
        head_dim=256,
    )

    t0 = time.time()
    results: Dict[str, Any] = {"label": args.label, "ckpt": args.ckpt, "ckpt_meta": meta}
    suites = [
        ("sudoku_4x4_play", 2, 2, 64, 7, 10000, 12),
        ("sudoku_6x6_play", 2, 3, 64, 10, 20000, 16),
        ("sudoku_9x9_play_easy", 3, 3, 40, 10, 30000, 16),
        ("sudoku_9x9_deduce_med", 3, 3, 96, 36, 40000, 1),
    ]
    with jax.set_mesh(mesh):
        rollout = vanilla_rollout.VanillaRollout(model, tok, cache_cfg)
        for name, br, bc, n_puz, n_blk, seed, mturns in suites:
            res = eval_sudoku_suite(
                rollout, tok, eos_ids, br, bc, n_puz, n_blk, seed, mturns,
                prefill_len=args.prefill_len,
                max_new_tokens=args.max_new_tokens,
            )
            results[name] = res
            print(f"[SUDOKU EVAL | {args.label}] {name}: {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    out_json = os.path.abspath(os.path.expanduser(args.out_json))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[SUDOKU EVAL | {args.label}] Saved to {out_json} ({results['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
