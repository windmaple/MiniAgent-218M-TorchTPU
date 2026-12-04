import json
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from datasets import load_dataset

from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tools_env import generate_synthetic_agentic_dataset

SFT_DIR = os.path.expanduser("~/data/miniagent/data/sft")
RL_DIR = os.path.expanduser("~/data/miniagent/data/rl")
EVAL_DIR = os.path.expanduser("~/data/miniagent/data/eval")
MID_SHARD_DIR = os.path.expanduser("~/data/miniagent/data/shards/agentic_mid")

os.makedirs(SFT_DIR, exist_ok=True)
os.makedirs(RL_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)
os.makedirs(MID_SHARD_DIR, exist_ok=True)


def _normalize_tool_schema(t: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(t, dict):
        return None
    if t.get("type") == "function" and isinstance(t.get("function"), dict):
        t = t["function"]
    name = t.get("name")
    if not name:
        return None
    out = {
        "name": str(name),
        "description": str(t.get("description", ""))[:300],
    }
    if "parameters" in t:
        out["parameters"] = t["parameters"]
    return out


def _extract_tools_from_text(sys_text: str) -> List[Dict[str, Any]]:
    m = re.search(r"<tools>\s*(.*?)\s*</tools>", sys_text, re.DOTALL)
    raw = m.group(1).strip() if m else None
    if raw:
        # Try JSON array first
        try:
            obj = json.loads(raw)
            if isinstance(obj, list):
                res = [_normalize_tool_schema(x) for x in obj]
                return [x for x in res if x]
            if isinstance(obj, dict):
                n = _normalize_tool_schema(obj)
                return [n] if n else []
        except Exception:
            # Try line-by-line JSON objects
            tools = []
            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    n = _normalize_tool_schema(json.loads(line))
                    if n:
                        tools.append(n)
                except Exception:
                    pass
            if tools:
                return tools
    # Glaive style: JSON objects after "Use them if required -"
    idx = sys_text.find("{")
    if idx != -1:
        decoder = json.JSONDecoder()
        pos = idx
        tools = []
        while pos < len(sys_text):
            nxt = sys_text.find("{", pos)
            if nxt == -1:
                break
            try:
                obj, end = decoder.raw_decode(sys_text, nxt)
                n = _normalize_tool_schema(obj)
                if n:
                    tools.append(n)
                pos = end
            except Exception:
                pos = nxt + 1
        return tools
    return []


def _format_tool_calls_canonical(calls: List[Dict[str, Any]]) -> str:
    blocks = []
    for c in calls:
        blocks.append(f"<tool_call>\n{json.dumps({'name': c['name'], 'arguments': c['arguments']}, ensure_ascii=False)}\n</tool_call>")
    return "\n".join(blocks)


def _extract_gsm8k_final_answer(ans_text: str) -> Optional[str]:
    if "####" in ans_text:
        return ans_text.split("####")[-1].strip().replace(",", "")
    return None


def _wrap_math_cot(solution: str, final_ans: Optional[str] = None) -> str:
    sol = solution.strip()
    if "<think>" in sol and "</think>" in sol:
        return sol
    if final_ans is not None:
        cot = sol.split("####")[0].strip()
        # Clean <<calc=val>> markers from GSM8K
        cot = re.sub(r"<<[^>]+>>", "", cot).strip()
        return f"<think>\n{cot}\n</think>\nThe answer is {final_ans}."
    # Try to find final sentence/boxed answer
    m = re.search(r"\\boxed\{([^{}]+)\}", sol)
    if m:
        ans = m.group(1).strip()
        return f"<think>\n{sol}\n</think>\nThe answer is {ans}."
    if "The answer is:" in sol:
        parts = sol.rsplit("The answer is:", 1)
        return f"<think>\n{parts[0].strip()}\n</think>\nThe answer is {parts[1].strip()}"
    lines = [l.strip() for l in sol.splitlines() if l.strip()]
    if len(lines) >= 2:
        return f"<think>\n{chr(10).join(lines[:-1])}\n</think>\n{lines[-1]}"
    return sol


# ============================================================
# Dataset Loaders -> Canonical {"tools": [...], "messages": [...], "source": ...}
# ============================================================

def load_smoltalk_subset(config: str, limit: int, math_cot: bool = False) -> List[Dict[str, Any]]:
    out = []
    try:
        ds = load_dataset("HuggingFaceTB/smoltalk", config, split="train", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            clean = []
            for m in msgs:
                role = m.get("role", "")
                content = (m.get("content") or "").strip()
                if role not in ("system", "user", "assistant") or not content:
                    continue
                if math_cot and role == "assistant":
                    content = _wrap_math_cot(content)
                clean.append({"role": role, "content": content})
            if any(m["role"] == "assistant" for m in clean) and any(m["role"] == "user" for m in clean):
                out.append({"tools": None, "messages": clean, "source": f"smoltalk/{config}"})
            if len(out) >= limit:
                break
    except Exception as e:
        print(f"[WARN] smoltalk/{config} failed: {e}", flush=True)
    print(f"  Loaded smoltalk/{config}: {len(out):,}", flush=True)
    return out


def load_gsm8k_train() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    ds = load_dataset("openai/gsm8k", "main", split="train")
    sft_out = []
    rl_out = []
    for row in ds:
        q = row["question"].strip()
        ans = _extract_gsm8k_final_answer(row["answer"])
        if not ans:
            continue
        wrapped = _wrap_math_cot(row["answer"], final_ans=ans)
        sft_out.append({
            "tools": None,
            "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": wrapped}],
            "source": "gsm8k_train",
        })
        rl_out.append({
            "task_type": "math",
            "prompt_messages": [{"role": "user", "content": q}],
            "tools": None,
            "ground_truth": {"answer": ans},
            "source": "gsm8k_train",
        })
    print(f"  Loaded gsm8k train: {len(sft_out):,}", flush=True)
    return sft_out, rl_out


def load_apigen_80k(limit: int) -> List[Dict[str, Any]]:
    out = []
    ds = load_dataset("HuggingFaceTB/smoltalk", "apigen-80k", split="train", streaming=True)
    for row in ds:
        msgs = row.get("messages") or []
        if len(msgs) < 3:
            continue
        tools = _extract_tools_from_text(msgs[0].get("content", ""))
        if not tools:
            continue
        user_msg = msgs[1].get("content", "").strip()
        asst_raw = msgs[2].get("content", "").strip()
        calls, bad = parse_tool_calls(asst_raw)
        if bad > 0 or not calls:
            continue
        # Concise grounded think + canonical tool call blocks
        call_names = ", ".join(c["name"] for c in calls)
        asst_clean = f"<think>\nTo answer the user's request, I should call: {call_names}.\n</think>\n{_format_tool_calls_canonical(calls)}"
        out.append({
            "tools": tools,
            "messages": [{"role": "user", "content": user_msg}, {"role": "assistant", "content": asst_clean}],
            "source": "apigen-80k",
            "ground_truth_calls": calls,
        })
        if len(out) >= limit:
            break
    print(f"  Loaded apigen-80k: {len(out):,}", flush=True)
    return out


def load_hermes_reasoning_tool_use(limit: int) -> List[Dict[str, Any]]:
    out = []
    ds = load_dataset("interstellarninja/hermes_reasoning_tool_use", split="train", streaming=True)
    for row in ds:
        convs = row.get("conversations") or []
        tools_raw = row.get("tools")
        tools = []
        if isinstance(tools_raw, str):
            try:
                parsed = json.loads(tools_raw)
                if isinstance(parsed, list):
                    tools = [x for x in (_normalize_tool_schema(t) for t in parsed) if x]
            except Exception:
                pass
        elif isinstance(tools_raw, list):
            tools = [x for x in (_normalize_tool_schema(t) for t in tools_raw) if x]

        msgs = []
        valid = True
        first_calls = None
        for c in convs:
            frm = c.get("from", "")
            val = (c.get("value") or "").strip()
            if frm == "system":
                if not tools:
                    tools = _extract_tools_from_text(val)
                continue
            if frm in ("human", "user"):
                msgs.append({"role": "user", "content": val})
            elif frm in ("gpt", "assistant"):
                # Keep <think> if present and canonicalize <tool_call>
                if "<tool_call>" in val:
                    calls, bad = parse_tool_calls(val)
                    if bad > 0 or not calls:
                        valid = False
                        break
                    if first_calls is None:
                        first_calls = calls
                    # Preserve <think> block (cap overly verbose thoughts at 900 chars for 218M model!)
                    tm = re.search(r"<think>(.*?)</think>", val, re.DOTALL)
                    if tm:
                        think = tm.group(1).strip()
                        if len(think) > 900:
                            think = think[:900].rsplit(".", 1)[0] + "."
                        val = f"<think>\n{think}\n</think>\n{_format_tool_calls_canonical(calls)}"
                    else:
                        val = _format_tool_calls_canonical(calls)
                msgs.append({"role": "assistant", "content": val})
            elif frm == "tool":
                if "<tool_response>" not in val:
                    val = f"<tool_response>\n{val}\n</tool_response>"
                msgs.append({"role": "tool", "content": val})
        if valid and tools and any(m["role"] == "assistant" for m in msgs):
            out.append({
                "tools": tools,
                "messages": msgs,
                "source": "hermes_reasoning_tool_use",
                "ground_truth_calls": first_calls or [],
            })
        if len(out) >= limit:
            break
    print(f"  Loaded hermes_reasoning_tool_use: {len(out):,}", flush=True)
    return out


def load_hermes_func_calling(limit: int) -> List[Dict[str, Any]]:
    out = []
    for cfg in ["func_calling", "func_calling_singleturn", "glaive_func_calling"]:
        try:
            ds = load_dataset("NousResearch/hermes-function-calling-v1", cfg, split="train", streaming=True)
            for row in ds:
                convs = row.get("conversations") or []
                tools = []
                tr = row.get("tools")
                if isinstance(tr, str):
                    try:
                        parsed = json.loads(tr)
                        if isinstance(parsed, list):
                            tools = [x for x in (_normalize_tool_schema(t) for t in parsed) if x]
                    except Exception:
                        pass
                msgs = []
                valid = True
                for c in convs:
                    frm = c.get("from", "")
                    val = (c.get("value") or "").strip()
                    if frm == "system":
                        if not tools:
                            tools = _extract_tools_from_text(val)
                        continue
                    if frm in ("human", "user"):
                        msgs.append({"role": "user", "content": val})
                    elif frm in ("gpt", "assistant"):
                        if "<tool_call>" in val:
                            calls, bad = parse_tool_calls(val)
                            if bad > 0 or not calls:
                                valid = False
                                break
                            names = ", ".join(x["name"] for x in calls)
                            val = f"<think>\nI should call {names} to fulfill this request.\n</think>\n{_format_tool_calls_canonical(calls)}"
                        msgs.append({"role": "assistant", "content": val})
                    elif frm == "tool":
                        if "<tool_response>" not in val:
                            val = f"<tool_response>\n{val}\n</tool_response>"
                        msgs.append({"role": "tool", "content": val})
                if valid and tools and any(m["role"] == "assistant" for m in msgs):
                    out.append({"tools": tools, "messages": msgs, "source": f"hermes_fc/{cfg}"})
                if len(out) >= limit:
                    break
        except Exception as e:
            print(f"[WARN] hermes-function-calling-v1/{cfg}: {e}", flush=True)
        if len(out) >= limit:
            break
    print(f"  Loaded hermes_function_calling_v1: {len(out):,}", flush=True)
    return out


def load_glaive_v2(limit_tool: int, limit_abstain: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    tool_out = []
    abstain_out = []
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    turn_re = re.compile(r"(USER:|ASSISTANT:|FUNCTION RESPONSE:)")
    for row in ds:
        sys_txt = row.get("system", "")
        chat = row.get("chat", "").replace("<|endoftext|>", "").strip()
        tools = _extract_tools_from_text(sys_txt)
        if not tools or not chat:
            continue
        parts = turn_re.split(chat)
        # parts = ["", "USER:", "...", "ASSISTANT:", "...", ...]
        msgs = []
        has_call = False
        valid = True
        first_calls = []
        i = 1
        while i + 1 < len(parts):
            tag = parts[i].strip()
            body = parts[i + 1].strip()
            i += 2
            if not body:
                continue
            if tag == "USER:":
                msgs.append({"role": "user", "content": body})
            elif tag == "FUNCTION RESPONSE:":
                msgs.append({"role": "tool", "content": f"<tool_response>\n{body}\n</tool_response>"})
            elif tag == "ASSISTANT:":
                if "<functioncall>" in body:
                    has_call = True
                    raw_fc = body.split("<functioncall>", 1)[1].strip()
                    # Glaive uses single-quoted JSON string for arguments: '{"a": 1}'
                    try:
                        # Replace single-quoted JSON value after "arguments":
                        fixed = re.sub(r'"arguments"\s*:\s*\'(.*?)\'\s*\}', lambda m: '"arguments": ' + m.group(1) + '}', raw_fc, flags=re.DOTALL)
                        obj = json.loads(fixed)
                        args = obj.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        if not isinstance(args, dict) or "name" not in obj:
                            valid = False
                            break
                        call = {"name": str(obj["name"]), "arguments": args}
                        if not first_calls:
                            first_calls.append(call)
                        msgs.append({
                            "role": "assistant",
                            "content": f"<think>\nI can use {call['name']} to help answer this.\n</think>\n{_format_tool_calls_canonical([call])}",
                        })
                    except Exception:
                        valid = False
                        break
                else:
                    msgs.append({"role": "assistant", "content": body})

        if not valid or len(msgs) < 2 or msgs[0]["role"] != "user":
            continue
        if has_call and len(tool_out) < limit_tool:
            tool_out.append({"tools": tools, "messages": msgs, "source": "glaive_v2_tool", "ground_truth_calls": first_calls})
        elif (not has_call) and len(abstain_out) < limit_abstain:
            # Wrap first assistant turn with concise abstention thinking
            if msgs[1]["role"] == "assistant" and "<think>" not in msgs[1]["content"]:
                msgs[1]["content"] = (
                    "<think>\nNone of the provided tools are needed or applicable here, so I will respond directly.\n</think>\n"
                    + msgs[1]["content"]
                )
            abstain_out.append({"tools": tools, "messages": msgs, "source": "glaive_v2_abstain", "ground_truth_calls": []})

        if len(tool_out) >= limit_tool and len(abstain_out) >= limit_abstain:
            break

    print(f"  Loaded glaive_v2: tool={len(tool_out):,}, abstain={len(abstain_out):,}", flush=True)
    return tool_out, abstain_out


def pack_sft_examples(
    tok: MiniAgentTokenizer,
    examples: List[Dict[str, Any]],
    seq_len: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pack SFT conversations into fixed seq_len blocks with assistant-only targets (-100 masked)."""
    all_x = []
    all_y = []

    cur_ids: List[int] = []
    cur_tgt: List[int] = []

    def flush():
        nonlocal cur_ids, cur_tgt
        if len(cur_ids) < 32:
            cur_ids, cur_tgt = [], []
            return
        # Pad up to seq_len
        pad_n = seq_len - len(cur_ids)
        if pad_n > 0:
            cur_ids.extend([tok.eot_id] * pad_n)
            cur_tgt.extend([-100] * pad_n)
        all_x.append(cur_ids[:seq_len])
        all_y.append(cur_tgt[:seq_len])
        cur_ids, cur_tgt = [], []

    kept_examples = 0
    for ex in examples:
        ids, mask = tok.encode_sft_example(ex["messages"], tools=ex.get("tools"), max_len=seq_len)
        if len(ids) < 16 or sum(mask) < 4:
            continue
        kept_examples += 1
        # Build next-token targets shifted by 1 within this conversation ONLY (never predict across doc boundary!)
        # For position i in [0..L-2], target is ids[i+1] if mask[i+1] == 1 else -100; last token predicts -100.
        ex_x = ids
        ex_y = [ids[i + 1] if mask[i + 1] == 1 else -100 for i in range(len(ids) - 1)] + [-100]
        # Append single EOT separator token (target=-100)
        ex_x = ex_x + [tok.eot_id]
        ex_y = ex_y + [-100]

        if len(ex_x) > seq_len:
            ex_x = ex_x[:seq_len]
            ex_y = ex_y[:seq_len]

        if len(cur_ids) + len(ex_x) > seq_len:
            flush()
        cur_ids.extend(ex_x)
        cur_tgt.extend(ex_y)
        if len(cur_ids) == seq_len:
            flush()

    flush()
    x_arr = np.array(all_x, dtype=np.uint16)
    y_arr = np.array(all_y, dtype=np.int32)
    valid_ratio = (y_arr != -100).mean() * 100.0
    print(f"  Packed {kept_examples:,} conversations -> {len(x_arr):,} sequences of len {seq_len} (assistant loss tokens: {valid_ratio:.1f}%)", flush=True)
    return x_arr, y_arr


def write_midtrain_agentic_shard(tok: MiniAgentTokenizer, examples: List[Dict[str, Any]]):
    """Create Stage 2 mid-training shard from clean ChatML reasoning, dialogue, and tool traces."""
    print("Building Stage 2 agentic_mid shard...", flush=True)
    buf = []
    for ex in examples:
        txt = tok.format_chat(ex["messages"], tools=ex.get("tools"), add_generation_prompt=False)
        ids = tok.encode(txt)
        if ids:
            buf.extend(ids)
            buf.append(tok.eot_id)
    arr = np.array(buf, dtype=np.uint16)
    out_path = os.path.join(MID_SHARD_DIR, "train_0000.bin")
    with open(out_path, "wb") as f:
        arr.tofile(f)
    meta = {"domain": "agentic_mid", "num_train_shards": 1, "total_train_tokens": int(len(arr))}
    with open(os.path.join(MID_SHARD_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Wrote agentic_mid/train_0000.bin ({len(arr)/1e6:.2f}M tokens)", flush=True)


def main():
    t0 = time.time()
    rng = random.Random(42)
    tok = MiniAgentTokenizer()
    print("=== Curating Unified Agentic SFT, RL & Eval Datasets ===", flush=True)

    # 1. Dialogue & Instruction Following
    d_magpie = load_smoltalk_subset("smol-magpie-ultra", 32000)
    d_everyday = load_smoltalk_subset("everyday-conversations", 2500)
    d_openhermes = load_smoltalk_subset("openhermes-100k", 20000)
    d_constraints = load_smoltalk_subset("smol-constraints", 6000)
    d_rewrite = load_smoltalk_subset("smol-rewrite", 4000)

    # 2. Reasoning / Math CoT
    d_gsm_sft, rl_gsm = load_gsm8k_train()
    d_metamath = load_smoltalk_subset("metamathqa-50k", 20000, math_cot=True)
    d_numina = load_smoltalk_subset("numina-cot-100k", 18000, math_cot=True)

    # 3. Real Tool Calling + Reasoning + Abstention
    d_hermes_reason = load_hermes_reasoning_tool_use(24000)
    d_hermes_fc = load_hermes_func_calling(12000)
    d_apigen = load_apigen_80k(20000)
    d_glaive_tool, d_glaive_abstain = load_glaive_v2(limit_tool=8000, limit_abstain=5500)

    # 4. Strictly partition held-out Eval (200 single-turn tool + abstention) and RL single-turn tool prompts (2000) BEFORE SFT!
    rng.shuffle(d_hermes_reason)
    rng.shuffle(d_apigen)
    rng.shuffle(d_glaive_abstain)

    eval_single_tool = d_hermes_reason[:100] + d_apigen[:50] + d_glaive_abstain[:50]
    rl_single_tool_raw = d_hermes_reason[100:900] + d_apigen[50:850] + d_glaive_abstain[50:450]

    sft_hermes_reason = d_hermes_reason[900:]
    sft_apigen = d_apigen[850:]
    sft_glaive_abstain = d_glaive_abstain[450:]

    # Save held-out single-turn tool eval set (200 examples: 150 tool-call + 50 abstention)
    eval_single_path = os.path.join(EVAL_DIR, "eval_tool_singleturn.jsonl")
    with open(eval_single_path, "w") as f:
        for ex in eval_single_tool:
            rec = {
                "tools": ex["tools"],
                "user_message": ex["messages"][0]["content"],
                "expected_calls": ex.get("ground_truth_calls", []),
                "should_abstain": len(ex.get("ground_truth_calls", [])) == 0,
                "source": ex["source"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Saved held-out single-turn tool eval: {len(eval_single_tool)} -> {eval_single_path}", flush=True)

    # 5. Synthetic Verified Multi-Turn Agentic Trajectories (strictly disjoint SFT / RL / Eval splits!)
    synth_sft = generate_synthetic_agentic_dataset(14000, seed=1001, split="sft")
    synth_rl = generate_synthetic_agentic_dataset(2000, seed=2002, split="rl")
    synth_eval = generate_synthetic_agentic_dataset(100, seed=9999, split="eval")

    eval_multi_path = os.path.join(EVAL_DIR, "eval_multiturn_agent.jsonl")
    with open(eval_multi_path, "w") as f:
        for ex in synth_eval:
            f.write(json.dumps({
                "category": ex["category"],
                "tools": ex["tools"],
                "user_message": ex["messages"][0]["content"],
                "eval_meta": ex["eval_meta"],
                "reference_messages": ex["messages"],
            }, ensure_ascii=False) + "\n")
    print(f"  Saved held-out multi-turn agent eval: {len(synth_eval)} -> {eval_multi_path}", flush=True)

    # 6. Build RL prompt pool (6,000 verifiable tasks: 2000 math + 2000 single-turn tool/abstain + 2000 live multi-turn agent)
    rng.shuffle(rl_gsm)
    rl_prompts = []
    rl_prompts.extend(rl_gsm[:2000])
    for ex in rl_single_tool_raw[:2000]:
        rl_prompts.append({
            "task_type": "single_tool",
            "prompt_messages": [{"role": "user", "content": ex["messages"][0]["content"]}],
            "tools": ex["tools"],
            "ground_truth": {
                "expected_calls": ex.get("ground_truth_calls", []),
                "should_abstain": len(ex.get("ground_truth_calls", [])) == 0,
            },
            "source": ex["source"],
        })
    for ex in synth_rl[:2000]:
        rl_prompts.append({
            "task_type": "multi_turn_agent",
            "prompt_messages": [{"role": "user", "content": ex["messages"][0]["content"]}],
            "tools": ex["tools"],
            "ground_truth": ex["eval_meta"],
            "source": f"synth_{ex['category']}",
        })
    rng.shuffle(rl_prompts)
    rl_path = os.path.join(RL_DIR, "rl_prompts.jsonl")
    with open(rl_path, "w") as f:
        for rec in rl_prompts:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Saved verifiable RL prompts: {len(rl_prompts):,} -> {rl_path}", flush=True)

    # 7. Combine SFT pool & split into train / val
    sft_all = (
        d_magpie
        + d_everyday
        + d_openhermes
        + d_constraints
        + d_rewrite
        + d_gsm_sft * 2  # upweight clean GSM8K CoT slightly
        + d_metamath
        + d_numina
        + sft_hermes_reason
        + d_hermes_fc
        + sft_apigen
        + d_glaive_tool
        + sft_glaive_abstain
        + synth_sft
    )
    rng.shuffle(sft_all)
    val_examples = sft_all[:1500]
    train_examples = sft_all[1500:]
    print(f"Total SFT examples: train={len(train_examples):,}, val={len(val_examples):,}", flush=True)

    # Also write Stage 2 agentic_mid pretrain shard (shuffled ChatML mix from train_examples!)
    write_midtrain_agentic_shard(tok, train_examples)

    # Pack SFT train & val
    print("Packing SFT train sequences (seq_len=2048)...", flush=True)
    x_tr, y_tr = pack_sft_examples(tok, train_examples, seq_len=2048)
    print("Packing SFT val sequences (seq_len=2048)...", flush=True)
    x_va, y_va = pack_sft_examples(tok, val_examples, seq_len=2048)

    np.save(os.path.join(SFT_DIR, "train_x.npy"), x_tr)
    np.save(os.path.join(SFT_DIR, "train_y.npy"), y_tr)
    np.save(os.path.join(SFT_DIR, "val_x.npy"), x_va)
    np.save(os.path.join(SFT_DIR, "val_y.npy"), y_va)

    summary = {
        "train_conversations": len(train_examples),
        "val_conversations": len(val_examples),
        "train_packed_seqs": int(len(x_tr)),
        "val_packed_seqs": int(len(x_va)),
        "train_tokens_M": round(len(x_tr) * 2048 / 1e6, 2),
        "rl_prompts": len(rl_prompts),
        "eval_tool_singleturn": len(eval_single_tool),
        "eval_multiturn_agent": len(synth_eval),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(SFT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("=== SFT / RL / EVAL DATA PREP COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
