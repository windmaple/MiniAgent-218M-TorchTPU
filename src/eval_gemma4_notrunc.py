#!/usr/bin/env python3
"""Zero-truncation Gemma 4 E2B-it native thinking + native tool-calling Sudoku eval.

Logs exact truncation counts alongside solve_rate, cell_acc, valid_move_rate,
exact_first_move, format_rate, and median/max tokens per turn across all 8 TPU chips.
"""
import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, "src")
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
    """Parse Gemma 4 native tool calls `<|tool_call>call:place{col:4,row:4,value:1}<tool_call|>` in order."""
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
            "immediately call `place` again for the next forced empty cell(s) - do not stop with a text message "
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
def generate_batch_logged(
    model,
    tok,
    messages_list: List[List[Dict[str, Any]]],
    device: torch.device,
    eos_ids: List[int],
    max_new_tokens: int = 16384,
    max_input_length: int = 8192,
    batch_size: int = 1,
):
    results = []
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
        raw_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_input_length)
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
        for row, rlen in zip(out, raw_lens):
            gen_ids = row[in_len:]
            # Strip trailing pad tokens to get true generated length
            non_pad = (gen_ids != tok.pad_token_id).nonzero(as_tuple=False)
            gen_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
            hit_cap = (gen_len >= max_new_tokens) or (rlen > max_input_length)
            raw = tok.decode(gen_ids[:gen_len], skip_special_tokens=False)
            results.append((raw, gen_len, hit_cap))
    return results


def eval_suite_notrunc(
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
    max_input_length: int,
    batch_size: int,
    rank: int,
    world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_puzzles, world_size))
    single_move = max_turns == 1
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in local_indices]
    states = [
        {
            "seed": base_seed + i,
            "env": e,
            "messages": make_initial_messages(e, single_move=single_move),
            "done": False,
            "solved": False,
            "format_ok": 0,
            "turns": 0,
            "trunc_turns": 0,
            "turn_toks": [],
        }
        for i, e in zip(local_indices, envs)
    ]

    for turn in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        msgs_batch = [states[i]["messages"] for i in active]
        gens = generate_batch_logged(
            model, tok, msgs_batch, device, eos_ids,
            max_new_tokens=max_new_tokens,
            max_input_length=max_input_length,
            batch_size=batch_size,
        )
        for i, (raw, gen_len, hit_cap) in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(gen_len)
            if hit_cap:
                st["trunc_turns"] += 1
                print(
                    f"[TRUNC DIAGNOSTIC | rank={rank} seed={st['seed']} turn={st['turns']} len={gen_len}] "
                    f"tail={raw[-220:]!r}",
                    flush=True,
                )
            moves = parse_gemma4_native_calls(raw)
            if not moves:
                st["done"] = True
                continue
            st["format_ok"] += 1
            if single_move:
                moves = moves[:1]

            st["messages"].append({
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "place", "arguments": mv}} for mv in moves],
            })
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
            if len(st["messages"]) > 40:
                st["messages"] = st["messages"][:2] + st["messages"][-38:]

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "cell_acc": st["env"].exact_moves / max(1, st["env"].n_blanks),
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "exact_first_move": 1.0 if st["env"].exact_moves >= 1 else 0.0,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "trunc_ep": 1 if st["trunc_turns"] > 0 else 0,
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

    tot_v = sum(r["valid_moves"] for r in all_recs)
    tot_inv = sum(r["invalid_moves"] for r in all_recs)
    all_toks = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "cell_acc_pct": round(float(np.mean([r["cell_acc"] for r in all_recs])) * 100.0, 2),
        "valid_move_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "exact_first_move_pct": round(float(np.mean([r["exact_first_move"] for r in all_recs])) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "truncated_episodes": int(sum(r["trunc_ep"] for r in all_recs)),
        "med_toks_per_turn": int(np.median(all_toks)) if all_toks else 0,
        "max_toks_per_turn": int(max(all_toks)) if all_toks else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--max_new_tokens", type=int, default=16384)
    parser.add_argument("--max_input_length", type=int, default=8192)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--suites", type=str, default="", help="Optional comma-separated subset of suites to re-run and merge")
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/eval/sudoku_gemma4_e2b_notrunc.json"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0

    tok = AutoTokenizer.from_pretrained(args.model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_ids = [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id)
    for sp in ["<turn|>", "<|tool_response>"]:
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.bfloat16).to(device).eval()

    if is_main:
        print(
            f"[GEMMA4 NOTRUNC] Loaded {args.model_id} on {world_size} TPU chips "
            f"(max_new_tokens={args.max_new_tokens}, max_input_length={args.max_input_length}, batch={args.batch_size}/chip)",
            flush=True,
        )

    t0 = time.time()
    results: Dict[str, Any] = {}
    if os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    results.update({
        "label": "gemma4_e2b_it_think_notrunc",
        "model_id": args.model_id,
        "enable_thinking": True,
        "native_tools": True,
        "max_new_tokens": args.max_new_tokens,
        "max_input_length": args.max_input_length,
    })
    only_suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    suites = [
        ("sudoku_4x4_play", 2, 2, 16, 7, 10000, 12),
        ("sudoku_6x6_play", 2, 3, 16, 10, 20000, 16),
        ("sudoku_9x9_play_easy", 3, 3, 16, 10, 30000, 16),
        ("sudoku_9x9_deduce_med", 3, 3, 32, 36, 40000, 1),
    ]
    for name, br, bc, n_puz, n_blk, seed, mturns in suites:
        if only_suites and name not in only_suites:
            continue
        ts = time.time()
        res = eval_suite_notrunc(
            model, tok, device, eos_ids, br, bc, n_puz, n_blk, seed, mturns,
            max_new_tokens=args.max_new_tokens,
            max_input_length=args.max_input_length,
            batch_size=args.batch_size,
            rank=rank, world_size=world_size,
        )
        results[name] = res
        if is_main:
            print(f"[GEMMA4 NOTRUNC] {name} ({time.time()-ts:.1f}s): {res}", flush=True)
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[GEMMA4 NOTRUNC] Saved to {args.out_json}", flush=True)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
