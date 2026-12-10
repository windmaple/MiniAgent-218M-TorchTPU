#!/usr/bin/env python3
"""Zero-truncation Gemma 4 E2B-it native thinking + native tool-calling FrozenLake evaluation.

Evaluates google/gemma-4-E2B-it on identical seeds (70000, 80000, 90000) to frozenlake_eval.py
with enable_thinking=True, native tools=[move], and max_new_tokens=6144 (0/96 truncated episodes).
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

from frozenlake_eval import HeldOutFrozenLakeEnv
from tpu_dist import cleanup_distributed, init_tpu_distributed


def move(direction: str) -> dict:
    """Move one step on the FrozenLake grid.

    Args:
        direction: Movement direction, one of 'up', 'down', 'left', or 'right'.
    """
    pass


def _strip_gemma_quotes(val: str) -> str:
    val = val.strip().replace('<|"|>', "").strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1]
    return val.strip()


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
    model, tok, messages_list: List[List[Dict[str, Any]]], device: torch.device,
    eos_ids: List[int], max_new_tokens: int = 6144, max_input_length: int = 16384, batch_size: int = 1,
):
    results = []
    for s in range(0, len(messages_list), batch_size):
        chunk = messages_list[s : s + batch_size]
        prompts = [
            tok.apply_chat_template(
                msgs, tools=[move], tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            for msgs in chunk
        ]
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
        for row in out:
            gen_ids = row[in_len:]
            non_pad = (gen_ids != tok.pad_token_id).nonzero(as_tuple=False)
            gen_len = int(non_pad[-1].item()) + 1 if len(non_pad) > 0 else 0
            hit_cap = gen_len >= max_new_tokens
            raw = tok.decode(gen_ids[:gen_len], skip_special_tokens=False)
            results.append((raw, gen_len, hit_cap))
    return results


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
            "done": False, "solved": False, "format_ok": 0, "turns": 0, "trunc_turns": 0, "turn_toks": [],
        })

    for _ in range(max_turns):
        active = [i for i, st in enumerate(states) if not st["done"]]
        if not active:
            break
        msgs_batch = [states[i]["messages"] for i in active]
        gens = generate_batch_gemma4(
            model, tok, msgs_batch, device, eos_ids, max_new_tokens=max_new_tokens, batch_size=batch_size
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
            calls = calls[:1] if is_slippery else calls[: max(1, max_turns - st["env"].step_count)]
            st["messages"].append({
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "move", "arguments": mv}} for mv in calls],
            })
            for mv in calls:
                resp, is_solved = st["env"].step(mv)
                st["messages"].append({"role": "tool", "name": "move", "content": json.dumps(resp, ensure_ascii=False)})
                if is_solved:
                    st["solved"] = True; st["done"] = True; break
                if st["env"].fell or st["env"].invalid_moves >= 4 or st["env"].step_count >= max_turns:
                    st["done"] = True; break

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "fell": 1.0 if st["env"].fell else 0.0,
            "steps": st["env"].step_count,
            "format_rate": st["format_ok"] / max(1, st["turns"]),
            "trunc_ep": 1 if st["trunc_turns"] > 0 else 0,
            "turn_toks": st["turn_toks"],
        }
        for st in states
    ]
    if world_size > 1:
        g = [None] * world_size
        dist.all_gather_object(g, local_recs)
        all_recs = [r for part in g for r in part]
    else:
        all_recs = local_recs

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--max_new_tokens", type=int, default=6144)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/frozenlake_218m/eval/frozenlake_gemma4_e2b_notrunc.json"))
    parser.add_argument("--only_suites", type=str, default="", help="Comma-separated suite names to run (merges into existing out_json)")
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

    t0 = time.time()
    results: Dict[str, Any] = {
        "label": "gemma4_e2b_it_think_notrunc",
        "model_id": args.model_id,
        "enable_thinking": True,
        "native_tools": True,
        "max_new_tokens": args.max_new_tokens,
    }
    if args.only_suites and os.path.exists(args.out_json):
        with open(args.out_json) as f:
            results = json.load(f)
    only_set = {s.strip() for s in args.only_suites.split(",") if s.strip()}
    for name, ng, n_g, seed, slip, mturns in [
        ("frozenlake_4x4_det", 4, 32, 70000, False, 16),
        ("frozenlake_8x8_det", 8, 32, 80000, False, 28),
        ("frozenlake_4x4_slippery", 4, 32, 90000, True, 24),
        ("frozenlake_8x8_slippery", 8, 32, 100000, True, 64),
    ]:
        if only_set and name not in only_set:
            continue
        ts = time.time()
        res = eval_gemma4_frozenlake(model, tok, device, eos_ids, ng, n_g, seed, slip, mturns, args.max_new_tokens, args.batch_size, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[GEMMA4 FROZENLAKE] {name:24s} ({time.time()-ts:.1f}s): {res}", flush=True)
            os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(results, f, indent=2)

    results["elapsed_sec"] = round(time.time() - t0, 1)
    if is_main:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
