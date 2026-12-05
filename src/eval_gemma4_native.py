#!/usr/bin/env python3
"""100% fair native Gemma 4 E2B-it comparison: enable_thinking=True, native tools=[place], max_new_tokens=2048.

Fixes Turn-2 multi-turn tool-loop prompt ("keep calling place until solved=true") and supports
multiple native tool calls per turn. Runs 8-way parallel across all 8 TPU v5e chips.
"""
import argparse
import json
import os
import re
import time
from typing import Any, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu
from transformers import AutoModelForCausalLM, AutoTokenizer

from sudoku_eval import HeldOutSudokuEnv
from tpu_dist import cleanup_distributed, init_tpu_distributed


def place(row: int, col: int, value: int) -> dict:
    """Place an integer digit at 1-indexed (row, col) on the Sudoku board.

    Args:
        row: 1-indexed row number.
        col: 1-indexed column number.
        value: Digit to place in the cell.
    """
    pass


def parse_gemma4_native_calls(raw_text: str) -> List[Dict[str, int]]:
    """Parse all Gemma 4 native tool calls `<|tool_call>call:place{col:4,row:4,value:1}<tool_call|>` in order."""
    calls: List[Dict[str, int]] = []
    bodies = re.findall(r"<\|tool_call>call:place\{([^}]*)\}<tool_call\|>", raw_text, flags=re.S)
    if not bodies:
        bodies = re.findall(r"call:place\{([^}]*)\}", raw_text, flags=re.S)
    for body in bodies:
        mr = re.search(r"row\s*:\s*(\d+)", body)
        mc = re.search(r"col\s*:\s*(\d+)", body)
        mv = re.search(r"value\s*:\s*(\d+)", body)
        if mr and mc and mv:
            calls.append({"row": int(mr.group(1)), "col": int(mc.group(1)), "value": int(mv.group(1))})
    if calls:
        return calls

    # Fallback: standard JSON or place(...)
    for raw in re.findall(r"\{[^{}]*\"row\"[^{}]*\"col\"[^{}]*\"value\"[^{}]*\}", raw_text, flags=re.S):
        try:
            obj = json.loads(raw)
            calls.append({"row": int(obj["row"]), "col": int(obj["col"]), "value": int(obj["value"])})
        except Exception:
            continue
    if calls:
        return calls

    for r, c, v in re.findall(
        r"place\s*\(\s*(?:row\s*=\s*)?(\d+)\s*,\s*(?:col\s*=\s*)?(\d+)\s*,\s*(?:value\s*=\s*)?(\d+)\s*\)",
        raw_text,
        flags=re.I,
    ):
        calls.append({"row": int(r), "col": int(c), "value": int(v)})
    return calls


def make_initial_messages(env: HeldOutSudokuEnv, single_move: bool = False) -> List[Dict[str, Any]]:
    base = env.prompt_messages()
    if single_move:
        sys_txt = "You are a precise Sudoku solver. Deduce one forced empty cell and call the `place` tool."
        user_txt = base[1]["content"]
    else:
        sys_txt = (
            "You are a precise Sudoku solver. Your goal is to solve the ENTIRE Sudoku puzzle by calling the "
            "`place` tool repeatedly until `solved` is true. After every tool response where `solved` is false, "
            "immediately call `place` again for the next forced empty cell(s) — do not stop with a text message "
            "until the entire board is solved."
        )
        user_txt = base[1]["content"].replace(
            "Fill one empty cell using the `place` tool.",
            "Solve the entire board by calling the `place` tool until `solved` is true.",
        )
    return [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": user_txt},
    ]


@torch.no_grad()
def generate_batch_native(
    model,
    tok,
    messages_list: List[List[Dict[str, Any]]],
    device: torch.device,
    eos_ids: List[int],
    max_new_tokens: int = 2048,
    batch_size: int = 8,
) -> List[str]:
    outputs_all: List[str] = []
    for s in range(0, len(messages_list), batch_size):
        chunk = messages_list[s : s + batch_size]
        prompts = [
            tok.apply_chat_template(
                msgs,
                tools=[place],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for msgs in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=3072)
        inp = {k: v.to(device) for k, v in inp.items()}
        in_len = inp["input_ids"].shape[1]
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            cache_implementation="static",
            eos_token_id=eos_ids,
            pad_token_id=tok.pad_token_id,
        )
        for row in out:
            outputs_all.append(tok.decode(row[in_len:], skip_special_tokens=False))
    return outputs_all


def eval_suite_native(
    model,
    tok,
    device: torch.device,
    eos_ids: List[int],
    box_r: int,
    box_c: int,
    n_puzzles: int,
    n_blanks: int,
    base_seed: int,
    max_turns: int,
    max_new_tokens: int,
    batch_size: int,
    rank: int,
    world_size: int,
) -> Dict[str, float]:
    local_indices = list(range(rank, n_puzzles, world_size))
    single_move = max_turns == 1
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in local_indices]
    states = [
        {
            "env": e,
            "messages": make_initial_messages(e, single_move=single_move),
            "done": False,
            "solved": False,
            "format_ok": 0,
            "turns": 0,
        }
        for e in envs
    ]

    for turn in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        msgs_batch = [states[i]["messages"] for i in active]
        gens = generate_batch_native(
            model, tok, msgs_batch, device, eos_ids,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        for i, raw in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            moves = parse_gemma4_native_calls(raw)
            if not moves:
                st["done"] = True
                continue
            st["format_ok"] += 1

            # Execute all emitted tool calls in order (1 move if single_move suite)
            if single_move:
                moves = moves[:1]

            tool_calls_payload = [
                {"type": "function", "function": {"name": "place", "arguments": mv}} for mv in moves
            ]
            st["messages"].append({"role": "assistant", "tool_calls": tool_calls_payload})

            for mv in moves:
                resp, is_solved = st["env"].step(mv)
                st["messages"].append({
                    "role": "tool",
                    "name": "place",
                    "content": json.dumps(resp, ensure_ascii=False),
                })
                if is_solved:
                    st["solved"] = True
                    st["done"] = True
                    break
                if st["env"].invalid_moves >= 4:
                    st["done"] = True
                    break

            # Keep message history bounded cleanly (system + initial user + recent tool history)
            if len(st["messages"]) > 10:
                st["messages"] = st["messages"][:2] + st["messages"][-8:]

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "cell_acc": st["env"].exact_moves / max(1, st["env"].n_blanks),
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "exact_first_move": 1.0 if st["env"].exact_moves >= 1 else 0.0,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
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
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "cell_acc_pct": round(float(np.mean([r["cell_acc"] for r in all_recs])) * 100.0, 2),
        "valid_move_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "exact_first_move_pct": round(float(np.mean([r["exact_first_move"] for r in all_recs])) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/sudoku_project/eval/sudoku_gemma4_e2b_think_2048.json"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Stop at <turn|> or <|tool_response>, NOT <tool_call|>, so multi-call turns complete cleanly!
    eos_ids = [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id)
    for special in ["<turn|>", "<|tool_response>"]:
        tid = tok.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device).eval()

    if is_main:
        print(
            f"[GEMMA4 2048] Loaded {args.model_id} on {world_size} TPU chips "
            f"(enable_thinking=True, native tools=[place], max_new_tokens={args.max_new_tokens}, batch={args.batch_size}/chip, eos={eos_ids})",
            flush=True,
        )

    t0 = time.time()
    results: Dict[str, Any] = {
        "label": "gemma4_e2b_it_think_native_2048",
        "model_id": args.model_id,
        "enable_thinking": True,
        "native_tools": True,
        "max_new_tokens": args.max_new_tokens,
    }
    suites = [
        ("sudoku_4x4_play", 2, 2, 64, 7, 10000, 12),
        ("sudoku_6x6_play", 2, 3, 64, 10, 20000, 16),
        ("sudoku_9x9_play_easy", 3, 3, 40, 10, 30000, 16),
        ("sudoku_9x9_deduce_med", 3, 3, 96, 36, 40000, 1),
    ]
    for name, br, bc, n_puz, n_blk, seed, mturns in suites:
        ts = time.time()
        res = eval_suite_native(
            model, tok, device, eos_ids, br, bc, n_puz, n_blk, seed, mturns,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            rank=rank, world_size=world_size,
        )
        results[name] = res
        if is_main:
            print(f"[GEMMA4 2048] {name} ({time.time()-ts:.1f}s): {res}", flush=True)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[GEMMA4 2048] Saved to {args.out_json}", flush=True)

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
