#!/usr/bin/env python3
"""Fair Zero-Truncation Gemma 4 E2B-it Evaluation across ALL 3 Held-Out Domains (Sudoku + Wordle + FrozenLake).

Uses Gemma 4's native thinking (`enable_thinking=True`), native tool calling (`tools=[place|guess|move]`),
and a generous `max_new_tokens=6144` budget so truncation is eliminated (~0 truncated episodes).
Runs 8-way parallel across all 8 TPU v5e chips on identical seeds/instances to `heldout_eval.py`.
"""
import argparse
import json
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List

import numpy as np
import torch
import torch.distributed as dist
import torch_tpu
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_gemma4_native import make_initial_messages as make_sudoku_messages
from eval_gemma4_native import parse_gemma4_native_calls as parse_place_calls
from eval_gemma4_native import place
from heldout_eval import HeldOutFrozenLakeEnv, HeldOutWordleEnv
from sudoku_eval import HeldOutSudokuEnv
from tpu_dist import cleanup_distributed, init_tpu_distributed
from word_lists import load_wordlists


# ============================================================
# Native Python Tool Definitions for Gemma 4 Chat Template
# ============================================================

def guess(word: str) -> dict:
    """Submit a valid 5-letter English word guess for Wordle.

    Args:
        word: A valid 5-letter English word.
    """
    pass


def move(direction: str) -> dict:
    """Move one step on the FrozenLake grid.

    Args:
        direction: Movement direction, one of 'up', 'down', 'left', or 'right'.
    """
    pass


def _strip_gemma_quotes(val: str) -> str:
    val = val.strip()
    val = val.replace('<|"|>', "").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1]
    return val.strip()


def parse_guess_calls(raw_text: str) -> List[Dict[str, str]]:
    calls: List[Dict[str, str]] = []
    bodies = re.findall(r"<\|tool_call>call:guess\{([^}]*)\}<tool_call\|>", raw_text, flags=re.S)
    if not bodies:
        bodies = re.findall(r"call:guess\{([^}]*)\}", raw_text, flags=re.S)
    for body in bodies:
        m = re.search(r"word\s*:\s*([^,}]+)", body)
        if m:
            w = _strip_gemma_quotes(m.group(1))
            if w:
                calls.append({"word": w})
    if calls:
        return calls
    for raw in re.findall(r"\{[^{}]*\"word\"\s*:\s*\"([^\"]+)\"[^{}]*\}", raw_text, flags=re.S):
        calls.append({"word": raw.strip()})
    if calls:
        return calls
    for w in re.findall(r"guess\s*\(\s*(?:word\s*=\s*)?['\"]?([A-Za-z]{5})['\"]?\s*\)", raw_text, flags=re.I):
        calls.append({"word": w})
    return calls


def parse_move_calls(raw_text: str) -> List[Dict[str, str]]:
    calls: List[Dict[str, str]] = []
    bodies = re.findall(r"<\|tool_call>call:move\{([^}]*)\}<tool_call\|>", raw_text, flags=re.S)
    if not bodies:
        bodies = re.findall(r"call:move\{([^}]*)\}", raw_text, flags=re.S)
    for body in bodies:
        m = re.search(r"direction\s*:\s*([^,}]+)", body)
        if m:
            d = _strip_gemma_quotes(m.group(1)).lower()
            if d:
                calls.append({"direction": d})
    if calls:
        return calls
    for raw in re.findall(r"\{[^{}]*\"direction\"\s*:\s*\"([^\"]+)\"[^{}]*\}", raw_text, flags=re.S):
        calls.append({"direction": raw.strip().lower()})
    if calls:
        return calls
    for d in re.findall(r"move\s*\(\s*(?:direction\s*=\s*)?['\"]?(up|down|left|right)['\"]?\s*\)", raw_text, flags=re.I):
        calls.append({"direction": d.lower()})
    return calls


@torch.no_grad()
def generate_batch_gemma4(
    model,
    tok,
    messages_list: List[List[Dict[str, Any]]],
    tools: List[Callable],
    device: torch.device,
    eos_ids: List[int],
    max_new_tokens: int = 6144,
    batch_size: int = 2,
):
    results = []
    for s in range(0, len(messages_list), batch_size):
        chunk = messages_list[s : s + batch_size]
        prompts = [
            tok.apply_chat_template(
                msgs,
                tools=tools,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for msgs in chunk
        ]
        inp = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096)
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
            gen_ids = row[in_len:]
            non_pad = (gen_ids != tok.pad_token_id).nonzero(as_tuple=False)
            gen_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
            hit_cap = gen_len >= max_new_tokens
            raw = tok.decode(gen_ids[:gen_len], skip_special_tokens=False)
            results.append((raw, gen_len, hit_cap))
    return results


def _gather(local_recs: List[dict], world_size: int) -> List[dict]:
    if world_size > 1:
        g = [None] * world_size
        dist.all_gather_object(g, local_recs)
        return [r for part in g for r in part]
    return local_recs


# ============================================================
# Domain Evaluators (Identical Seeds to heldout_eval.py!)
# ============================================================

def eval_gemma4_wordle(
    model, tok, device, eos_ids, n_games: int, base_seed: int, midgame: bool,
    max_new_tokens: int, batch_size: int, rank: int, world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_games, world_size))
    envs = [HeldOutWordleEnv(seed=base_seed + i, midgame=midgame) for i in local_indices]
    states = []
    for e in envs:
        base = e.prompt_messages()
        sys_txt = (
            "You are a sharp Wordle player. Your goal is to solve the 5-letter Wordle puzzle by calling the "
            "`guess` tool repeatedly until `solved` is true or guesses run out. After every tool response where "
            "`solved` is false, immediately call `guess` again with your next 5-letter English word."
        )
        states.append({
            "env": e,
            "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": base[1]["content"]}],
            "done": False,
            "solved": False,
            "format_ok": 0,
            "turns": 0,
            "trunc_turns": 0,
            "turn_toks": [],
        })

    for _ in range(9):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        gens = generate_batch_gemma4(
            model, tok, [states[i]["messages"] for i in active], [guess], device, eos_ids,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        for i, (raw, gen_len, hit_cap) in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(gen_len)
            if hit_cap:
                st["trunc_turns"] += 1
            calls = parse_guess_calls(raw)
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            mv = calls[0]
            st["messages"].append({
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "guess", "arguments": mv}}],
            })
            resp, is_solved = st["env"].step(mv)
            st["messages"].append({
                "role": "tool",
                "name": "guess",
                "content": json.dumps(resp, ensure_ascii=False),
            })
            if is_solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].guesses_used >= st["env"].max_guesses or st["env"].invalid_moves >= 3:
                st["done"] = True

    all_recs = _gather([
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "guesses_used": st["env"].guesses_used,
            "valid_moves": st["env"].valid_moves,
            "invalid_moves": st["env"].invalid_moves,
            "consistent_moves": st["env"].consistent_moves,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "trunc_ep": 1 if st["trunc_turns"] > 0 else 0,
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ], world_size)
    tot_v = sum(r["valid_moves"] for r in all_recs)
    tot_inv = sum(r["invalid_moves"] for r in all_recs)
    tot_cons = sum(r["consistent_moves"] for r in all_recs)
    solved_g = [r["guesses_used"] for r in all_recs if r["solved"] > 0.5]
    all_toks = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "avg_guesses_solved": round(float(np.mean(solved_g)), 2) if solved_g else 0.0,
        "valid_word_rate_pct": round(tot_v / max(1, tot_v + tot_inv) * 100.0, 2),
        "consistent_guess_rate_pct": round(tot_cons / max(1, tot_v) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "truncated_episodes": int(sum(r["trunc_ep"] for r in all_recs)),
        "med_toks_per_turn": int(np.median(all_toks)) if all_toks else 0,
        "max_toks_per_turn": int(max(all_toks)) if all_toks else 0,
    }


def eval_gemma4_frozenlake(
    model, tok, device, eos_ids, n_grid: int, n_games: int, base_seed: int, is_slippery: bool,
    max_turns: int, max_new_tokens: int, batch_size: int, rank: int, world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_games, world_size))
    envs = [HeldOutFrozenLakeEnv(n=n_grid, seed=base_seed + i, is_slippery=is_slippery) for i in local_indices]
    states = []
    for e in envs:
        base = e.prompt_messages()
        if is_slippery:
            sys_txt = (
                "You are a risk-aware FrozenLake navigation agent. The ice is SLIPPERY (1/3 intended, 1/3 perp left, 1/3 perp right; edges keep you in place). "
                "Call `move(direction)` ONE step at a time and re-plan from your actual reported position until `solved` is true."
            )
        else:
            sys_txt = (
                "You are a precise FrozenLake navigation agent. Reach Goal 'G' without falling into any Hole 'H'. "
                "Keep calling `move(direction)` until `solved` is true (you may emit one or multiple sequential `move` tool calls per turn)."
            )
        states.append({
            "env": e,
            "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": base[1]["content"]}],
            "done": False,
            "solved": False,
            "format_ok": 0,
            "turns": 0,
            "trunc_turns": 0,
            "turn_toks": [],
        })

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        msgs_batch = []
        for i in active:
            m = states[i]["messages"]
            if len(m) > 22:
                m = m[:2] + m[-20:]
            msgs_batch.append(m)
        gens = generate_batch_gemma4(
            model, tok, msgs_batch, [move], device, eos_ids,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        for i, (raw, gen_len, hit_cap) in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(gen_len)
            if hit_cap:
                st["trunc_turns"] += 1
            calls = parse_move_calls(raw)
            if not calls:
                st["done"] = True
                continue
            st["format_ok"] += 1
            # In slippery mode, execute 1 action per turn so agent sees actual position before next step
            if is_slippery:
                calls = calls[:1]
            else:
                calls = calls[: max(1, max_turns - st["env"].step_count)]
            st["messages"].append({
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "move", "arguments": mv}} for mv in calls],
            })
            for mv in calls:
                resp, is_solved = st["env"].step(mv)
                st["messages"].append({
                    "role": "tool",
                    "name": "move",
                    "content": json.dumps(resp, ensure_ascii=False),
                })
                if is_solved:
                    st["solved"] = True
                    st["done"] = True
                    break
                if st["env"].fell or st["env"].invalid_moves >= 4 or st["env"].step_count >= max_turns:
                    st["done"] = True
                    break

    all_recs = _gather([
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "fell": 1.0 if st["env"].fell else 0.0,
            "steps": st["env"].step_count,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "trunc_ep": 1 if st["trunc_turns"] > 0 else 0,
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ], world_size)
    solved_s = [r["steps"] for r in all_recs if r["solved"] > 0.5]
    all_toks = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "hole_fall_rate_pct": round(float(np.mean([r["fell"] for r in all_recs])) * 100.0, 2),
        "avg_steps_solved": round(float(np.mean(solved_s)), 2) if solved_s else 0.0,
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "truncated_episodes": int(sum(r["trunc_ep"] for r in all_recs)),
        "med_toks_per_turn": int(np.median(all_toks)) if all_toks else 0,
        "max_toks_per_turn": int(max(all_toks)) if all_toks else 0,
    }


def eval_gemma4_sudoku(
    model, tok, device, eos_ids, box_r: int, box_c: int, n_puzzles: int, n_blanks: int,
    base_seed: int, max_turns: int, max_new_tokens: int, batch_size: int, rank: int, world_size: int,
) -> Dict[str, Any]:
    local_indices = list(range(rank, n_puzzles, world_size))
    single_move = (max_turns == 1)
    envs = [HeldOutSudokuEnv(box_r, box_c, n_blanks=n_blanks, seed=base_seed + i) for i in local_indices]
    states = [
        {
            "env": e,
            "messages": make_sudoku_messages(e, single_move=single_move),
            "done": False, "solved": False, "format_ok": 0, "turns": 0, "trunc_turns": 0, "turn_toks": [],
        }
        for e in envs
    ]
    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        gens = generate_batch_gemma4(
            model, tok, [states[i]["messages"] for i in active], [place], device, eos_ids,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        for i, (raw, gen_len, hit_cap) in zip(active, gens):
            st = states[i]
            st["turns"] += 1
            st["turn_toks"].append(gen_len)
            if hit_cap:
                st["trunc_turns"] += 1
            moves = parse_place_calls(raw)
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
                st["messages"].append({"role": "tool", "name": "place", "content": json.dumps(resp, ensure_ascii=False)})
                if is_solved:
                    st["solved"] = True
                    st["done"] = True
                    break
                if st["env"].invalid_moves >= 4:
                    st["done"] = True
                    break
            if len(st["messages"]) > 10:
                st["messages"] = st["messages"][:2] + st["messages"][-8:]

    all_recs = _gather([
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
    ], world_size)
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
    parser.add_argument("--max_new_tokens", type=int, default=6144)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--domains", type=str, default="wordle,frozenlake,sudoku", help="Comma-separated domains to run")
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/general_agent/eval/gemma4_e2b_general_notrunc.json"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
    if is_main:
        load_wordlists()
    if world_size > 1:
        dist.barrier()
    load_wordlists()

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

    # Load existing results if resuming / merging domains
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
    })

    domains = {d.strip().lower() for d in args.domains.split(",") if d.strip()}
    t0 = time.time()

    def _save():
        if is_main:
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)

    if "wordle" in domains:
        for name, n_g, seed, mid in [
            ("wordle_play", 32, 50000, False),
            ("wordle_midgame", 32, 60000, True),
        ]:
            if name in results:
                if is_main:
                    print(f"[GEMMA4 GENERAL] {name:24s}: already cached, skipping.", flush=True)
                continue
            ts = time.time()
            res = eval_gemma4_wordle(model, tok, device, eos_ids, n_g, seed, mid, args.max_new_tokens, args.batch_size, rank, world_size)
            results[name] = res
            if is_main:
                print(f"[GEMMA4 GENERAL] {name:24s} ({time.time()-ts:.1f}s): {res}", flush=True)
            _save()

    if "frozenlake" in domains:
        for name, ng, n_g, seed, slip, mturns in [
            ("frozenlake_4x4_det", 4, 32, 70000, False, 16),
            ("frozenlake_8x8_det", 8, 32, 80000, False, 28),
            ("frozenlake_4x4_slippery", 4, 32, 90000, True, 24),
        ]:
            if name in results:
                if is_main:
                    print(f"[GEMMA4 GENERAL] {name:24s}: already cached, skipping.", flush=True)
                continue
            ts = time.time()
            res = eval_gemma4_frozenlake(model, tok, device, eos_ids, ng, n_g, seed, slip, mturns, args.max_new_tokens, args.batch_size, rank, world_size)
            results[name] = res
            if is_main:
                print(f"[GEMMA4 GENERAL] {name:24s} ({time.time()-ts:.1f}s): {res}", flush=True)
            _save()

    if "sudoku" in domains:
        for name, br, bc, n_puz, n_blk, seed, mturns in [
            ("sudoku_4x4_play", 2, 2, 16, 7, 10000, 12),
            ("sudoku_6x6_play", 2, 3, 16, 10, 20000, 16),
            ("sudoku_9x9_play_easy", 3, 3, 16, 10, 30000, 16),
            ("sudoku_9x9_deduce_med", 3, 3, 32, 36, 40000, 1),
        ]:
            ts = time.time()
            res = eval_gemma4_sudoku(model, tok, device, eos_ids, br, bc, n_puz, n_blk, seed, mturns, args.max_new_tokens, args.batch_size, rank, world_size)
            results[name] = res
            if is_main:
                print(f"[GEMMA4 GENERAL] {name:24s} ({time.time()-ts:.1f}s): {res}", flush=True)
            _save()

    results["elapsed_sec"] = round(time.time() - t0, 1)
    _save()
    if is_main:
        print(f"[GEMMA4 GENERAL] COMPLETE! Saved to {args.out_json}", flush=True)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
