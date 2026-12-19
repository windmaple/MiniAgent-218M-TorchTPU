#!/usr/bin/env python3
"""Zero-truncation Gemma 4 E2B-it Sudoku eval using Tunix built-in Gemma 4 + Sampler.

Pure JAX / Tunix implementation (no PyTorch or TorchTPU) running 8-chip data-parallel
inference with Gemma 4's native thinking mode (`enable_thinking=True`) and tool calling.
"""
import argparse
import json
import os
import re
import time
from typing import Any, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from tunix.generate import sampler as tunix_sampler
from tunix.models.gemma4 import config as gemma4_cfg
from tunix.models.gemma4 import model as gemma4_model
from tunix.models.gemma4 import params_safetensors as gemma4_params

from sudoku_eval_tunix import HeldOutSudokuEnv
from tunix_utils import make_dp_mesh


def place(row: int, col: int, value: int) -> dict:
    """Place an integer digit at 1-indexed (row, col) on the Sudoku board.

    Args:
        row: 1-indexed row number.
        col: 1-indexed column number.
        value: Digit to place in the cell.
    """
    pass


def parse_gemma4_native_calls(raw_text: str) -> List[Dict[str, int]]:
    """Parse Gemma 4 native tool calls `<|tool_call>call:place{col:4,row:4,value:1}<tool_call|>`."""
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

    for raw in re.findall(r'\{[^{}]*"row"[^{}]*"col"[^{}]*"value"[^{}]*\}', raw_text, flags=re.S):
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


def generate_batch_tunix(
    sampler: tunix_sampler.Sampler,
    tok,
    messages_list: List[List[Dict[str, Any]]],
    eos_ids: List[int],
    max_new_tokens: int,
    max_input_length: int,
    fixed_batch_size: int,
):
    """Run Tunix `Sampler` over all active conversations in a single DP call."""
    n_real = len(messages_list)
    prompts = [
        tok.apply_chat_template(
            msgs,
            tools=[place],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        for msgs in messages_list
    ]
    raw_lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    if n_real < fixed_batch_size:
        prompts = prompts + [prompts[0]] * (fixed_batch_size - n_real)

    out = sampler(
        input_strings=prompts,
        max_generation_steps=max_new_tokens,
        max_prompt_length=max_input_length,
        echo=False,
        temperature=0.0,
        eos_tokens=eos_ids,
    )
    results = []
    for text, toks, rlen in zip(out.text[:n_real], out.tokens[:n_real], raw_lens):
        gen_len = int(len(np.asarray(toks)))
        hit_cap = (gen_len >= max_new_tokens) or (rlen > max_input_length)
        results.append((text, gen_len, hit_cap))
    return results


def eval_suite_notrunc(
    sampler: tunix_sampler.Sampler,
    tok,
    eos_ids: List[int],
    box_r: int,
    box_c: int,
    n_puzzles: int,
    n_blanks: int,
    base_seed: int,
    max_turns: int,
    max_new_tokens: int,
    max_input_length: int,
) -> Dict[str, Any]:
    single_move = max_turns == 1
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in range(n_puzzles)]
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
        for i, e in enumerate(envs)
    ]

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        msgs_batch = [states[i]["messages"] for i in active]
        gens = generate_batch_tunix(
            sampler,
            tok,
            msgs_batch,
            eos_ids,
            max_new_tokens=max_new_tokens,
            max_input_length=max_input_length,
            fixed_batch_size=n_puzzles,
        )
        for i, (raw, gen_len, hit_cap) in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(gen_len)
            if hit_cap:
                st["trunc_turns"] += 1
                print(
                    f"[TRUNC DIAGNOSTIC | seed={st['seed']} turn={st['turns']} len={gen_len}] "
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

    all_recs = [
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
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it", help="HF repo ID or local safetensors dir")
    parser.add_argument("--max_new_tokens", type=int, default=16384)
    parser.add_argument("--max_input_length", type=int, default=8192)
    parser.add_argument("--suites", type=str, default="", help="Optional comma-separated subset of suites")
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m/eval/sudoku_gemma4_e2b_notrunc.json"))
    args = parser.parse_args()

    local_dir = args.model_id if os.path.isdir(args.model_id) else snapshot_download(args.model_id)
    tok = AutoTokenizer.from_pretrained(local_dir)
    eos_ids = [tok.eos_token_id] if isinstance(tok.eos_token_id, int) else list(tok.eos_token_id)
    for sp in ["<turn|>", "<|tool_response>"]:
        tid = tok.convert_tokens_to_ids(sp)
        if isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    mesh = make_dp_mesh()
    cfg = gemma4_model.ModelConfig.gemma4_e2b_it(
        sharding_config=gemma4_cfg.ShardingConfig.get_default_sharding(is_sampling=True)
    )
    with jax.set_mesh(mesh):
        model = gemma4_params.create_model_from_safe_tensors(
            local_dir, cfg, mesh=mesh, dtype=jnp.bfloat16, text_only=True
        )
        cache_cfg = tunix_sampler.CacheConfig(
            cache_size=args.max_input_length + args.max_new_tokens,
            num_layers=35,
            num_kv_heads=1,
            head_dim=512,
        )
        sampler = tunix_sampler.Sampler(model, tok, cache_config=cache_cfg)

    print(
        f"[GEMMA4 TUNIX] Loaded {args.model_id} on {jax.device_count()} TPU chips "
        f"(max_new_tokens={args.max_new_tokens}, max_input_length={args.max_input_length})",
        flush=True,
    )

    t0 = time.time()
    out_json = os.path.abspath(os.path.expanduser(args.out_json))
    results: Dict[str, Any] = {}
    if os.path.exists(out_json):
        with open(out_json) as f:
            results = json.load(f)
    results.update({
        "label": "gemma4_e2b_it_think_notrunc",
        "model_id": args.model_id,
        "framework": "tunix-gemma4",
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
    with jax.set_mesh(mesh):
        for name, br, bc, n_puz, n_blk, seed, mturns in suites:
            if only_suites and name not in only_suites:
                continue
            ts = time.time()
            res = eval_suite_notrunc(
                sampler,
                tok,
                eos_ids,
                br,
                bc,
                n_puz,
                n_blk,
                seed,
                mturns,
                max_new_tokens=args.max_new_tokens,
                max_input_length=args.max_input_length,
            )
            results[name] = res
            print(f"[GEMMA4 TUNIX] {name} ({time.time()-ts:.1f}s): {res}", flush=True)
            os.makedirs(os.path.dirname(out_json), exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(results, f, indent=2)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[GEMMA4 TUNIX] Saved to {out_json}", flush=True)


if __name__ == "__main__":
    main()
