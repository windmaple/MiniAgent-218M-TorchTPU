#!/usr/bin/env python3
"""Run Sudoku agent inference on the final Stage 5 Gemma 3 270M checkpoint using SGLang.

Supports both SGLang-JAX on TPU (`sgl_jax`) and SGLang on GPU / TorchTPU (`sglang`).
Loads the HuggingFace `safetensors` checkpoint exported from Stage 5 GRPO
(`~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage5_grpo_sudoku/best`).

Example usage:
  python src/infer_sglang.py --suite 4x4 --num_puzzles 8 --verbose
  python src/infer_sglang.py --suite all --num_puzzles 0   # full 264-board held-out benchmark
"""
import argparse
import os
import time
from typing import Any, Dict, List

import numpy as np
from transformers import AutoTokenizer

try:
    from sgl_jax.srt.entrypoints.engine import Engine as SglEngine
    SGLANG_BACKEND = "sglang-jax"
except ImportError:
    import sglang as sgl
    SglEngine = sgl.Engine
    SGLANG_BACKEND = "sglang"

from csp_envs import fmt_tool_resp
from sudoku_eval_tunix import HeldOutSudokuEnv, SUDOKU_TOOL_SCHEMA
from tokenizer_utils import encode_text, format_chat, parse_tool_calls

DEFAULT_MODEL_DIR = os.path.expanduser(
    "~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage5_grpo_sudoku/best"
)

SUITES = {
    "4x4": ("sudoku_4x4_play", 2, 2, 64, 7, 10000, 12),
    "6x6": ("sudoku_6x6_play", 2, 3, 64, 10, 20000, 16),
    "9x9_easy": ("sudoku_9x9_play_easy", 3, 3, 40, 10, 30000, 16),
    "9x9_med": ("sudoku_9x9_deduce_med", 3, 3, 96, 36, 40000, 1),
}

# Gemma 3 stop token IDs: <eos>=1, <end_of_turn>=106
STOP_TOKEN_IDS = [1, 106]


def run_sudoku_suite(
    engine: SglEngine,
    tok,
    sampling_params: Dict[str, Any],
    box_r: int,
    box_c: int,
    n_puzzles: int,
    n_blanks: int,
    base_seed: int,
    max_turns: int,
    prefill_len: int = 1536,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run batched multi-turn Sudoku inference over `n_puzzles` held-out boards."""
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

    t0 = time.time()
    for turn in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break

        # Pass exact token IDs (add_special_tokens=False) to match Stage 3-5 training tokenization
        prompt_ids: List[List[int]] = []
        for i in active:
            msgs = states[i]["messages"]
            if len(msgs) > 14:
                msgs = msgs[:2] + msgs[-12:]
            prompt_ids.append(
                encode_text(tok, format_chat(msgs, tools=SUDOKU_TOOL_SCHEMA, add_generation_prompt=True))[-prefill_len:]
            )

        outputs = engine.generate(input_ids=prompt_ids, sampling_params=sampling_params)
        if isinstance(outputs, dict):
            outputs = [outputs]

        for i, out in zip(active, outputs):
            st = states[i]
            txt = out["text"].strip()
            meta = out.get("meta_info", {})
            n_toks = int(meta.get("completion_tokens", 0))
            finish_reason = meta.get("finish_reason", {})
            is_trunc = (
                finish_reason.get("type") == "length"
                if isinstance(finish_reason, dict)
                else finish_reason == "length"
            )
            st["turns"] += 1
            st["turn_toks"].append(n_toks)
            if is_trunc:
                st["truncated_turns"] += 1
            st["messages"].append({"role": "assistant", "content": txt})

            if verbose and i == 0:
                print(f"\n--- Puzzle 0 | Turn {turn + 1} ({n_toks} tok) ---\n{txt}", flush=True)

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

    elapsed = max(1e-6, time.time() - t0)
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
        "med_toks_per_turn": int(np.median(toks_all)) if toks_all else 0,
        "gen_tok_per_sec": round(sum(toks_all) / elapsed, 1),
        "elapsed_sec": round(elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="SGLang inference for Stage 5 Gemma 3 270M Sudoku checkpoint")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL_DIR, help="Path to exported HF safetensors dir")
    parser.add_argument("--suite", type=str, default="4x4", choices=["4x4", "6x6", "9x9_easy", "9x9_med", "all"])
    parser.add_argument("--num_puzzles", type=int, default=8, help="Puzzles per suite (0 = full held-out count)")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--tp_size", type=int, default=1)
    parser.add_argument("--verbose", action="store_true", help="Print reasoning trace for puzzle 0")
    args = parser.parse_args()

    model_dir = os.path.abspath(os.path.expanduser(args.model))
    if not os.path.exists(os.path.join(model_dir, "model.safetensors")):
        raise FileNotFoundError(
            f"No model.safetensors found in {model_dir}. "
            "Export the Stage 5 checkpoint to HF safetensors first (see train_tunix_grpo.py)."
        )

    tok = AutoTokenizer.from_pretrained(model_dir)
    engine_kwargs: Dict[str, Any] = {
        "model_path": model_dir,
        "dtype": "bfloat16",
        "tp_size": args.tp_size,
        "context_length": args.max_model_len,
    }
    if SGLANG_BACKEND == "sglang-jax":
        engine_kwargs["device"] = "tpu"

    engine = SglEngine(**engine_kwargs)
    sampling_params = {
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "stop_token_ids": STOP_TOKEN_IDS,
    }

    prefill_len = max(256, args.max_model_len - args.max_new_tokens)
    try:
        selected = list(SUITES.keys()) if args.suite == "all" else [args.suite]
        for key in selected:
            name, br, bc, full_n, n_blk, seed, max_turns = SUITES[key]
            n = full_n if args.num_puzzles <= 0 else min(args.num_puzzles, full_n)
            res = run_sudoku_suite(
                engine, tok, sampling_params, br, bc, n, n_blk, seed, max_turns,
                prefill_len=prefill_len, verbose=args.verbose,
            )
            print(f"[{SGLANG_BACKEND} | {name}] {res}", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
