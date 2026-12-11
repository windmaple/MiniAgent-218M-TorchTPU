#!/usr/bin/env python3
"""Zero-truncation Gemma 4 E2B-it native thinking + native tool-calling Wordle evaluation.

Evaluates google/gemma-4-E2B-it on identical seeds (50000+, 60000+) to wordle_eval.py
with enable_thinking=True, native tools=[guess], max_input_length=16384, max_new_tokens=16384.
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

from tpu_dist import cleanup_distributed, init_tpu_distributed
from word_lists import load_wordlists
from wordle_eval import HeldOutWordleEnv


def guess(word: str) -> dict:
    """Submit a valid 5-letter English word guess in Wordle.

    Args:
        word: A valid 5-letter English word.
    """
    pass


def _strip_gemma_quotes(val: str) -> str:
    val = val.strip().replace('<|"|>', "").strip()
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
            w = _strip_gemma_quotes(m.group(1)).upper()
            if w:
                calls.append({"word": w})
    if calls:
        return calls
    for raw in re.findall(r"\{[^{}]*\"word\"\s*:\s*\"([^\"]+)\"[^{}]*\}", raw_text, flags=re.S):
        calls.append({"word": raw.strip().upper()})
    if calls:
        return calls
    for w in re.findall(r"guess\s*\(\s*(?:word\s*=\s*)?['\"]?([A-Za-z]{5})['\"]?\s*\)", raw_text, flags=re.I):
        calls.append({"word": w.upper()})
    return calls


@torch.no_grad()
def generate_batch_gemma4(
    model, tok, messages_list: List[List[Dict[str, Any]]], device: torch.device,
    eos_ids: List[int], max_new_tokens: int = 16384, max_input_length: int = 16384, batch_size: int = 1,
):
    results = []
    for s in range(0, len(messages_list), batch_size):
        chunk = messages_list[s : s + batch_size]
        prompts = [
            tok.apply_chat_template(
                msgs, tools=[guess], tokenize=False, add_generation_prompt=True, enable_thinking=True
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
            "You are a sharp Wordle deduction agent. Maintain an explicit constraint ledger "
            "(GREEN confirmed positions, YELLOW required letters & forbidden positions, GRAY excluded letters), "
            "verify your candidate 5-letter English word against every constraint, and call `guess(word=...)` ONE word at a time."
        )
        states.append({
            "env": e,
            "messages": [{"role": "system", "content": sys_txt}, {"role": "user", "content": base[1]["content"]}],
            "done": False, "solved": False, "format_ok": 0, "turns": 0, "trunc_turns": 0, "turn_toks": [],
        })

    for _ in range(8):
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
            st["messages"].append({"role": "tool", "name": "guess", "content": json.dumps(resp, ensure_ascii=False)})
            if is_solved:
                st["solved"] = True; st["done"] = True
            elif st["env"].guesses_used >= st["env"].max_guesses or st["env"].invalid_moves >= 4:
                st["done"] = True

    local_recs = [
        {
            "solved": 1.0 if st["solved"] else 0.0,
            "guesses": st["env"].guesses_used,
            "valid_rate": st["env"].valid_moves / max(1, st["env"].valid_moves + st["env"].invalid_moves),
            "consistent_rate": st["env"].consistent_moves / max(1, st["env"].valid_moves) if st["env"].valid_moves > 0 else 0.0,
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

    solved_g = [r["guesses"] for r in all_recs if r["solved"] > 0.5]
    all_toks = [t for r in all_recs for t in r["turn_toks"]]
    return {
        "n": len(all_recs),
        "solve_rate_pct": round(float(np.mean([r["solved"] for r in all_recs])) * 100.0, 2),
        "avg_guesses_solved": round(float(np.mean(solved_g)), 2) if solved_g else 0.0,
        "valid_word_rate_pct": round(float(np.mean([r["valid_rate"] for r in all_recs])) * 100.0, 2),
        "consistent_guess_rate_pct": round(float(np.mean([r["consistent_rate"] for r in all_recs])) * 100.0, 2),
        "format_rate_pct": round(float(np.mean([r["format_rate"] for r in all_recs])) * 100.0, 2),
        "truncated_episodes": int(sum(r["trunc_ep"] for r in all_recs)),
        "med_toks_per_turn": int(np.median(all_toks)) if all_toks else 0,
        "max_toks_per_turn": int(max(all_toks)) if all_toks else 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="google/gemma-4-E2B-it")
    parser.add_argument("--max_new_tokens", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--out_json", type=str, default=os.path.expanduser("~/data/wordle_218m/eval/wordle_gemma4_e2b_notrunc.json"))
    args = parser.parse_args()

    rank, world_size, local_rank, device = init_tpu_distributed()
    is_main = rank == 0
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

    t0 = time.time()
    results: Dict[str, Any] = {
        "label": "gemma4_e2b_it_think_notrunc",
        "model_id": args.model_id,
        "enable_thinking": True,
        "native_tools": True,
        "max_new_tokens": args.max_new_tokens,
    }
    for name, n_g, seed, mid in [
        ("wordle_play", 32, 50000, False),
        ("wordle_midgame", 32, 60000, True),
    ]:
        ts = time.time()
        res = eval_gemma4_wordle(model, tok, device, eos_ids, n_g, seed, mid, args.max_new_tokens, args.batch_size, rank, world_size)
        results[name] = res
        if is_main:
            print(f"[GEMMA4 WORDLE] {name:16s} ({time.time()-ts:.1f}s): {res}", flush=True)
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
