from concurrent.futures import ThreadPoolExecutor
import json
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmark_envs import (
    ALFWorldEnv,
    ALFWorldWorkerPool,
    BFCLMultiTurnEnv,
    CountdownRegistry,
    MBPPSandboxEnv,
    ReasoningGymRegistry,
    score_countdown,
    score_reasoning_gym,
)
from tokenizer_utils import MiniAgentTokenizer, extract_think_and_response, parse_tool_calls


# ============================================================
# Shared Verifiable Scoring Helpers (Torch-Free!)
# ============================================================

def extract_numbers(text: str) -> List[float]:
    raw = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    out = []
    for x in raw:
        try:
            out.append(float(x.replace(",", "")))
        except Exception:
            pass
    return out


def extract_final_math_number(text: str) -> Optional[float]:
    _, resp = extract_think_and_response(text)
    target = resp if resp else text
    for pat in [
        r"<answer>\s*\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*</answer>",
        r"\\boxed\{([^{}]+)\}",
        r"(?:final answer|the answer|answer)\s*(?:is|:)\s*\*?\*?\$?(-?\d+(?:,\d{3})*(?:\.\d+)?)",
        r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)",
    ]:
        m = re.search(pat, target, re.IGNORECASE)
        if m:
            nums = extract_numbers(m.group(1))
            if nums:
                return nums[-1]
    nums = extract_numbers(target)
    return nums[-1] if nums else None


def _norm_val(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 4)
    if isinstance(v, str):
        s = v.strip().lower()
        try:
            return round(float(s), 4)
        except Exception:
            return s
    if isinstance(v, list):
        return [_norm_val(x) for x in v]
    if isinstance(v, dict):
        return {str(k).strip().lower(): _norm_val(val) for k, val in v.items()}
    return v


def score_single_tool_calls(pred_calls: List[dict], gt_calls: List[dict]) -> Tuple[float, dict]:
    if not gt_calls:
        return (1.0 if not pred_calls else 0.0), {"exact": not pred_calls, "name_match": not pred_calls}
    if not pred_calls:
        return 0.0, {"exact": False, "name_match": False}

    pred_names = [c["name"].strip().lower() for c in pred_calls]
    gt_names = [c["name"].strip().lower() for c in gt_calls]
    name_exact = (pred_names == gt_names)

    matched_score = 0.0
    used = set()
    exact_calls = 0
    for gc in gt_calls:
        best_s = 0.0
        best_j = -1
        gname = gc["name"].strip().lower()
        gargs = _norm_val(gc.get("arguments", {}))
        for j, pc in enumerate(pred_calls):
            if j in used:
                continue
            if pc["name"].strip().lower() != gname:
                continue
            pargs = _norm_val(pc.get("arguments", {}))
            if pargs == gargs:
                best_s = 1.0
                best_j = j
                break
            if isinstance(gargs, dict) and isinstance(pargs, dict) and gargs:
                hits = sum(1 for k, v in gargs.items() if k in pargs and pargs[k] == v)
                extra_pen = max(0, len(pargs) - len(gargs)) * 0.1
                s = max(0.3, 0.3 + 0.7 * (hits / len(gargs)) - extra_pen)
                if s > best_s:
                    best_s = s
                    best_j = j
            elif not gargs and not pargs:
                best_s = 1.0
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            matched_score += best_s
            if best_s >= 0.999:
                exact_calls += 1

    extra_calls = max(0, len(pred_calls) - len(gt_calls))
    score = max(0.0, matched_score / len(gt_calls) - 0.25 * extra_calls)
    exact = (exact_calls == len(gt_calls)) and (len(pred_calls) == len(gt_calls))
    return score, {"exact": exact, "name_match": name_exact}


# ============================================================
# Smart Sliding-Window Prompt Formatter
# ============================================================

def encode_prompt_fitting(
    tok: MiniAgentTokenizer,
    messages: List[Dict[str, str]],
    tools: Optional[List[Any]],
    prefill_len: int,
) -> List[int]:
    """Encode prompt preserving system + tool schemas + initial user goal if multi-turn history exceeds prefill_len."""
    full_ids = tok.encode(tok.format_chat(messages, tools=tools, add_generation_prompt=True))
    if len(full_ids) <= prefill_len or len(messages) <= 2:
        return full_ids

    keep_tail = len(messages) - 1
    while keep_tail >= 1:
        cand = [messages[0]] + messages[-keep_tail:]
        cand_ids = tok.encode(tok.format_chat(cand, tools=tools, add_generation_prompt=True))
        if len(cand_ids) <= prefill_len:
            return cand_ids
        keep_tail -= 2 if keep_tail > 2 else 1
    return tok.encode(tok.format_chat([messages[0], messages[-1]], tools=tools, add_generation_prompt=True))


# ============================================================
# Unified Multi-Benchmark Rollout Engine (100% Standard Envs!)
# ============================================================

def make_countdown_prompt(nums: List[int], target: int) -> str:
    return (
        f"Using the numbers {nums}, create an arithmetic expression using +, -, *, / "
        f"(each number used exactly once) that equals {target}. "
        f"Show your reasoning in <think>...</think> and put the final expression inside <answer>...</answer>."
    )


def make_rg_prompt(question: str) -> str:
    return (
        f"{question.strip()}\n\n"
        f"Think step by step inside <think>...</think> and place your concise final answer inside <answer>...</answer>."
    )


def run_benchmark_rollouts(
    generator: Any,
    tok: MiniAgentTokenizer,
    episode_specs: List[dict],
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.95,
    mbpp_workers: int = 8,
    alfworld_pool: Optional[ALFWorldWorkerPool] = None,
    adaptive_turn_tokens: bool = True,
) -> Tuple[List[dict], List[float], List[dict]]:
    """Run parallel batch across ALFWorld (8-worker pool), BFCL v4 Multi-Turn, MBPP Sandbox, Countdown, Reasoning-Gym, GSM8K, Single-Turn Tool."""
    states: List[dict] = []
    max_outer_turns = 1
    prefill_len = getattr(generator, "prefill_len", 1152)

    # Batch-reset ALL ALFWorld episodes in parallel across 8 spawned CPU workers!
    aw_reset_items = []
    for idx_sp, spec in enumerate(episode_specs):
        if spec["kind"] == "alfworld":
            aw_max = int(spec.get("max_turns", 16))
            aw_reset_items.append((idx_sp, spec.get("split", "train"), int(spec["idx"]), aw_max))

    aw_reset_map: Dict[int, Tuple[Any, str]] = {}
    use_pool = (alfworld_pool is not None) or (len(aw_reset_items) >= 4)
    if aw_reset_items and use_pool:
        if alfworld_pool is None:
            alfworld_pool = ALFWorldWorkerPool.get_shared(num_workers=8)
        aw_reset_map = alfworld_pool.reset_batch(aw_reset_items)

    for idx_sp, spec in enumerate(episode_specs):
        kind = spec["kind"]
        if kind == "alfworld":
            aw_max = int(spec.get("max_turns", 16))
            if idx_sp in aw_reset_map:
                tools, prompt = aw_reset_map[idx_sp]
                env_obj = None
            else:
                env_obj = ALFWorldEnv(split=spec.get("split", "train"), game_idx=int(spec["idx"]), max_turns=aw_max)
                tools, prompt = env_obj.reset()
            max_outer_turns = max(max_outer_turns, aw_max + 1)
            states.append({
                "kind": kind,
                "env": env_obj,
                "aw_slot": idx_sp if idx_sp in aw_reset_map else None,
                "aw_done": False,
                "env_name": f"alfworld_{spec.get('split', 'train')}" if spec.get("split", "train") != "train" else "alfworld",
                "tools": tools,
                "messages": [{"role": "user", "content": prompt}],
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "max_turns": aw_max,
                "done": False,
                "spec": spec,
            })
        elif kind == "bfcl_multi_turn":
            env = BFCLMultiTurnEnv(split=spec.get("split", "train"), idx=int(spec["idx"]))
            tools, first_q = env.reset()
            bfcl_max = int(spec.get("max_turns", 12))
            max_outer_turns = max(max_outer_turns, bfcl_max)
            states.append({
                "kind": kind,
                "env": env,
                "env_name": "bfcl_multi_turn",
                "tools": tools,
                "messages": [{"role": "user", "content": first_q}],
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "bfcl_step_in_turn": 0,
                "bfcl_total_turns": 0,
                "max_turns": bfcl_max,
                "done": False,
                "spec": spec,
            })
        elif kind == "mbpp_sandbox":
            env = MBPPSandboxEnv(split=spec.get("split", "train"), idx=int(spec["idx"]))
            tools, prompt = env.reset()
            max_outer_turns = max(max_outer_turns, env.max_turns + 1)
            states.append({
                "kind": kind,
                "env": env,
                "env_name": "mbpp_sandbox",
                "tools": tools,
                "messages": [{"role": "user", "content": prompt}],
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "max_turns": env.max_turns,
                "done": False,
                "spec": spec,
            })
        elif kind == "countdown":
            ds = CountdownRegistry.get_split(spec.get("split", "train"))
            row = ds[int(spec["idx"]) % len(ds)]
            nums, target = [int(x) for x in row["nums"]], int(row["target"])
            states.append({
                "kind": kind,
                "env": None,
                "env_name": "countdown",
                "tools": None,
                "messages": [{"role": "user", "content": make_countdown_prompt(nums, target)}],
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "nums": nums,
                "target": target,
                "max_turns": 0,
                "done": False,
                "spec": spec,
            })
        elif kind == "reasoning_gym":
            rg_task = spec["rg_task"]
            split = spec.get("split", "train")
            ds = ReasoningGymRegistry.get_dataset(rg_task, split)
            entry = ds[int(spec["idx"]) % len(ds)]
            states.append({
                "kind": kind,
                "env": None,
                "env_name": f"rg_{rg_task}",
                "tools": None,
                "messages": [{"role": "user", "content": make_rg_prompt(entry["question"])}],
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "rg_task": rg_task,
                "rg_split": split,
                "rg_idx": int(spec["idx"]),
                "max_turns": 0,
                "done": False,
                "spec": spec,
            })
        else:
            states.append({
                "kind": kind,
                "env": None,
                "env_name": kind,
                "tools": spec.get("tools"),
                "messages": list(spec["prompt_messages"]),
                "tool_calls_made": [],
                "malformed_calls": 0,
                "assistant_texts": [],
                "max_turns": 0,
                "done": False,
                "spec": spec,
            })

    with ThreadPoolExecutor(max_workers=mbpp_workers) as pool:
        for turn in range(max_outer_turns):
            active = [i for i, st in enumerate(states) if not st["done"]]
            if not active:
                break

            # Adaptive per-turn decode budget: Turn 0 gets full 256 (Countdown/RG/GSM8K/MBPP);
            # Turns 1-3 get 192 (MBPP debug + BFCL + ALFWorld); Turns 4+ (ONLY ALFWorld/BFCL tool calls) get 96!
            if adaptive_turn_tokens:
                if turn == 0:
                    turn_max_new = max_new_tokens
                elif turn <= 3:
                    turn_max_new = min(max_new_tokens, 192)
                else:
                    turn_max_new = min(max_new_tokens, 96)
            else:
                turn_max_new = max_new_tokens

            prompts = [
                encode_prompt_fitting(tok, states[i]["messages"], states[i]["tools"], prefill_len)
                for i in active
            ]
            gens = generator.generate_many(
                prompts, max_new_tokens=turn_max_new, temperature=temperature, top_p=top_p
            )

            aw_pool_steps = []  # (slot, tool_name, arguments)
            mbpp_pending = []   # (state_idx, tool_name, arguments)

            for i, g_ids in zip(active, gens):
                st = states[i]
                clean_ids = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
                text = tok.decode(clean_ids, skip_special_tokens=False).strip()
                st["assistant_texts"].append(text)
                st["messages"].append({"role": "assistant", "content": text})

                calls, bad = parse_tool_calls(text)
                st["malformed_calls"] += bad
                kind = st["kind"]

                if kind == "alfworld":
                    if calls and turn < st["max_turns"] and not st["aw_done"]:
                        c = calls[0]
                        st["tool_calls_made"].append(c)
                        if st["aw_slot"] is not None:
                            aw_pool_steps.append((st["aw_slot"], c["name"], c["arguments"]))
                        else:
                            obs = st["env"].step(c["name"], c["arguments"])
                            st["aw_done"] = bool(st["env"].done)
                            st["messages"].append({
                                "role": "tool",
                                "content": f"<tool_response>\n{json.dumps(obs, ensure_ascii=False)}\n</tool_response>",
                            })
                            if st["aw_done"]:
                                st["done"] = True
                    else:
                        st["done"] = True

                elif kind == "bfcl_multi_turn":
                    env_b: BFCLMultiTurnEnv = st["env"]
                    if calls and st["bfcl_step_in_turn"] < env_b.max_steps_per_user_turn and st["bfcl_total_turns"] < st["max_turns"] - 1:
                        exec_calls = calls[:5]
                        st["tool_calls_made"].extend(exec_calls)
                        results = env_b.execute_step_calls(exec_calls)
                        resp_txt = "\n".join(f"<tool_response>\n{r}\n</tool_response>" for r in results)
                        st["messages"].append({"role": "tool", "content": resp_txt})
                        st["bfcl_step_in_turn"] += 1
                        st["bfcl_total_turns"] += 1
                    else:
                        nxt = env_b.finish_user_turn_and_get_next()
                        if nxt is not None and st["bfcl_total_turns"] < st["max_turns"] - 1:
                            st["messages"].append({"role": "user", "content": nxt})
                            st["bfcl_step_in_turn"] = 0
                            st["bfcl_total_turns"] += 1
                        else:
                            st["done"] = True

                elif kind == "mbpp_sandbox":
                    if calls and turn < st["max_turns"]:
                        c = calls[0]
                        st["tool_calls_made"].append(c)
                        mbpp_pending.append((i, c["name"], c["arguments"]))
                    else:
                        st["done"] = True

                else:
                    st["done"] = True

            # Execute parallel ALFWorld steps across 8 spawned workers!
            if aw_pool_steps and alfworld_pool is not None:
                step_res = alfworld_pool.step_batch(aw_pool_steps)
                for slot, (obs, is_done, _is_won) in step_res.items():
                    st = states[slot]
                    st["aw_done"] = is_done
                    st["messages"].append({
                        "role": "tool",
                        "content": f"<tool_response>\n{json.dumps(obs, ensure_ascii=False)}\n</tool_response>",
                    })
                    if is_done:
                        st["done"] = True

            # Execute parallel MBPP sandbox steps
            if mbpp_pending:
                futs = [
                    (i, pool.submit(states[i]["env"].step, tname, targs))
                    for (i, tname, targs) in mbpp_pending
                ]
                for i, fut in futs:
                    obs = fut.result()
                    states[i]["messages"].append({
                        "role": "tool",
                        "content": f"<tool_response>\n{json.dumps(obs, ensure_ascii=False)}\n</tool_response>",
                    })

        # Parallel ALFWorld & MBPP final evaluations!
        aw_eval_items = []
        mbpp_eval_futs = {}
        for idx_s, st in enumerate(states):
            last_txt = st["assistant_texts"][-1] if st["assistant_texts"] else ""
            if st["kind"] == "alfworld" and st["aw_slot"] is not None:
                aw_eval_items.append((st["aw_slot"], last_txt, len(st["tool_calls_made"]), st["malformed_calls"]))
            elif st["kind"] == "mbpp_sandbox":
                mbpp_eval_futs[idx_s] = pool.submit(
                    st["env"].evaluate, last_txt, st["tool_calls_made"], st["malformed_calls"]
                )

        aw_eval_map = alfworld_pool.eval_batch(aw_eval_items) if (aw_eval_items and alfworld_pool is not None) else {}

        rewards: List[float] = []
        infos: List[dict] = []
        for idx_s, st in enumerate(states):
            last_text = st["assistant_texts"][-1] if st["assistant_texts"] else ""
            kind = st["kind"]
            if kind == "alfworld":
                if st["aw_slot"] is not None:
                    r, info = aw_eval_map[st["aw_slot"]]
                else:
                    r, info = st["env"].evaluate(last_text, st["tool_calls_made"], st["malformed_calls"])
            elif kind == "bfcl_multi_turn":
                r, info = st["env"].evaluate(st["malformed_calls"])
            elif kind == "mbpp_sandbox":
                r, info = mbpp_eval_futs[idx_s].result()
            elif kind == "countdown":
                r, info = score_countdown(last_text, st["nums"], st["target"])
            elif kind == "reasoning_gym":
                r, info = score_reasoning_gym(last_text, st["rg_task"], st["rg_split"], st["rg_idx"])
            elif kind == "gsm8k_math":
                gt = st["spec"]["ground_truth"]
                th, _ = extract_think_and_response(last_text)
                try:
                    gt_val = float(str(gt["answer"]).replace(",", "").strip())
                except Exception:
                    gt_val = None
                pred_val = extract_final_math_number(last_text)
                ok = (
                    pred_val is not None
                    and gt_val is not None
                    and abs(pred_val - gt_val) <= max(1e-3, 1e-4 * abs(gt_val))
                )
                r = (
                    (1.0 if ok else 0.0)
                    + (0.10 if (th and len(th) >= 20 and "</think>" in last_text) else 0.0)
                    - (0.30 if "<tool_call>" in last_text else 0.0)
                )
                info = {"correct": float(ok), "env": "gsm8k_math"}
            else:
                gt = st["spec"]["ground_truth"]
                th, resp = extract_think_and_response(last_text)
                has_th = (th is not None and len(th) >= 15)
                calls, bad = parse_tool_calls(last_text)
                if gt.get("should_abstain", False):
                    ok = (len(calls) == 0 and bad == 0 and len(resp) >= 10)
                    r = (1.0 if ok else -0.45) + (0.10 if has_th else 0.0)
                    info = {"correct": float(ok), "env": "single_abstain"}
                else:
                    if bad > 0 or not calls:
                        r = -0.30
                        info = {"correct": 0.0, "env": "single_tool"}
                    else:
                        sc, s_info = score_single_tool_calls(calls, gt.get("expected_calls", []))
                        r = 0.20 + 0.80 * sc + (0.10 if has_th else 0.0)
                        info = {"correct": float(s_info["exact"]), "env": "single_tool"}
            rewards.append(float(r))
            infos.append(info)

    return states, rewards, infos


def build_trajectory_tensor(
    tok: MiniAgentTokenizer,
    state: dict,
    max_seq_len: int = 1536,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ids, mask = tok.encode_sft_example(state["messages"], tools=state["tools"], max_len=max_seq_len)
    if len(ids) < 8 or sum(mask) < 2:
        return None
    x = ids[:-1]
    y = ids[1:]
    m = mask[1:]
    pad_n = max_seq_len - len(x)
    if pad_n > 0:
        x = x + [tok.eot_id] * pad_n
        y = y + [0] * pad_n
        m = m + [0] * pad_n
    else:
        x = x[:max_seq_len]
        y = y[:max_seq_len]
        m = m[:max_seq_len]
    if sum(m) == 0:
        return None
    return np.array(x, dtype=np.int64), np.array(y, dtype=np.int64), np.array(m, dtype=np.float32)
