import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch_tpu
from datasets import load_dataset

try:
    import wandb
except ImportError:
    wandb = None

from benchmark_envs import (
    ALFWorldRegistry,
    BFCLRegistry,
    CountdownRegistry,
    MBPPRegistry,
    RG_TASKS,
    load_bfcl_single_turn_eval,
    score_bfcl_single_turn,
)
from benchmark_rollout import extract_final_math_number, run_benchmark_rollouts
from generation import BatchedTPUGenerator, run_multiturn_agent_batch
from model import MiniAgentGPT, load_checkpoint
from tokenizer_utils import MiniAgentTokenizer, extract_think_and_response, parse_tool_calls
from tools_env import ALL_TOOL_SCHEMAS


@torch.no_grad()
def eval_val_ppl(
    model: MiniAgentGPT,
    shards_root: str,
    device: torch.device,
    seq_len: int = 1024,
    batch_size: int = 8,
    max_batches: int = 32,
) -> Dict[str, float]:
    model.eval()
    compiled = torch.compile(lambda x, y: model(x, y), backend="tpu", dynamic=False)
    out = {}
    for dom in ["fineweb_edu", "cosmopedia", "finemath", "code"]:
        vp = os.path.join(shards_root, dom, "val.bin")
        if not os.path.exists(vp):
            continue
        mm = np.memmap(vp, dtype=np.uint16, mode="r")
        nb = min(max_batches, (len(mm) - 1) // (batch_size * seq_len))
        losses = []
        for b in range(nb):
            off = b * batch_size * seq_len
            chunk = mm[off : off + batch_size * seq_len + 1].astype(np.int64)
            x = torch.from_numpy(chunk[:-1].reshape(batch_size, seq_len)).to(device)
            y = torch.from_numpy(chunk[1:].reshape(batch_size, seq_len)).to(device)
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                loss = compiled(x, y)
            losses.append(loss.item())
        ml = float(np.mean(losses))
        out[f"{dom}_loss"] = round(ml, 4)
        out[f"{dom}_ppl"] = round(math.exp(min(20.0, ml)), 2)
    return out


@torch.no_grad()
def score_mc_choices(
    model: MiniAgentGPT,
    tok: MiniAgentTokenizer,
    examples: List[Tuple[str, List[str], int]],
    device: torch.device,
    pad_len: int = 256,
    batch_size: int = 32,
) -> float:
    model.eval()
    compiled_lp = torch.compile(
        lambda x, y: model.compute_per_token_logprobs(x, y, chunks=4),
        backend="tpu",
        dynamic=False,
    )

    flat_x, flat_y, flat_m = [], [], []
    meta = []
    for ex_idx, (ctx, choices, _label) in enumerate(examples):
        ctx_ids = tok.encode(ctx)
        for c_idx, ch in enumerate(choices):
            ch_ids = tok.encode(ch)
            if not ch_ids:
                ch_ids = [tok.eot_id]
            full = (ctx_ids + ch_ids)[-pad_len:]
            c_len = min(len(ch_ids), len(full) - 1)
            x = full[:-1]
            y = full[1:]
            m = [0.0] * (len(y) - c_len) + [1.0] * c_len
            pad_n = pad_len - len(x)
            if pad_n > 0:
                x = x + [0] * pad_n
                y = y + [0] * pad_n
                m = m + [0.0] * pad_n
            flat_x.append(x[:pad_len])
            flat_y.append(y[:pad_len])
            flat_m.append(m[:pad_len])
            meta.append((ex_idx, c_idx, max(1, len(ch.strip()))))

    n_total = len(flat_x)
    scores: Dict[int, Dict[int, float]] = {}
    for s in range(0, n_total, batch_size):
        chunk_x = flat_x[s : s + batch_size]
        chunk_y = flat_y[s : s + batch_size]
        chunk_m = flat_m[s : s + batch_size]
        real_n = len(chunk_x)
        while len(chunk_x) < batch_size:
            chunk_x.append([0] * pad_len)
            chunk_y.append([0] * pad_len)
            chunk_m.append([0.0] * pad_len)
        xb = torch.tensor(chunk_x, dtype=torch.long, device=device)
        yb = torch.tensor(chunk_y, dtype=torch.long, device=device)
        mb = torch.tensor(chunk_m, dtype=torch.float32, device=device)
        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            lps = compiled_lp(xb, yb)
        ll_sum = (lps * mb).sum(dim=1)[:real_n].cpu().tolist()
        for j, ll in enumerate(ll_sum):
            ex_idx, c_idx, char_len = meta[s + j]
            scores.setdefault(ex_idx, {})[c_idx] = ll / char_len

    correct = 0
    for ex_idx, (_ctx, choices, label) in enumerate(examples):
        sc = scores[ex_idx]
        pred = max(sc.keys(), key=lambda k: sc[k])
        if pred == label:
            correct += 1
    return correct / max(1, len(examples))


def eval_zero_shot_benchmarks(model: MiniAgentGPT, tok: MiniAgentTokenizer, device: torch.device) -> Dict[str, float]:
    res = {}
    try:
        ds = load_dataset("Rowan/hellaswag", split="validation[:400]")
        ex = [(r["ctx"].strip(), [" " + e.strip() for e in r["endings"]], int(r["label"])) for r in ds]
        res["hellaswag_acc"] = round(score_mc_choices(model, tok, ex, device, pad_len=256), 4)
        print(f"  HellaSwag (n=400): {res['hellaswag_acc']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  HellaSwag skipped: {e}", flush=True)

    try:
        try:
            ds = load_dataset("baber/piqa", split="validation[:400]")
        except Exception:
            ds = load_dataset("ybisk/piqa", split="validation[:400]")
        ex = [(f"Question: {r['goal'].strip()}\nAnswer:", [" " + r["sol1"].strip(), " " + r["sol2"].strip()], int(r["label"])) for r in ds]
        res["piqa_acc"] = round(score_mc_choices(model, tok, ex, device, pad_len=256), 4)
        print(f"  PIQA (n=400): {res['piqa_acc']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  PIQA skipped: {e}", flush=True)

    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test[:400]")
        ex = []
        for r in ds:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] in labels:
                ex.append((f"Question: {r['question'].strip()}\nAnswer:", [" " + t.strip() for t in texts], labels.index(r["answerKey"])))
        res["arc_easy_acc"] = round(score_mc_choices(model, tok, ex, device, pad_len=256), 4)
        print(f"  ARC-Easy (n={len(ex)}): {res['arc_easy_acc']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  ARC-Easy skipped: {e}", flush=True)

    try:
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test[:400]")
        ex = []
        for r in ds:
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] in labels:
                ex.append((f"Question: {r['question'].strip()}\nAnswer:", [" " + t.strip() for t in texts], labels.index(r["answerKey"])))
        res["arc_challenge_acc"] = round(score_mc_choices(model, tok, ex, device, pad_len=256), 4)
        print(f"  ARC-Challenge (n={len(ex)}): {res['arc_challenge_acc']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  ARC-Challenge skipped: {e}", flush=True)

    try:
        ds = load_dataset("cais/mmlu", "all", split="test")
        step = max(1, len(ds) // 400)
        ex = []
        for i in range(0, len(ds), step):
            if len(ex) >= 400:
                break
            r = ds[i]
            ex.append((f"Question: {r['question'].strip()}\nAnswer:", [" " + c.strip() for c in r["choices"]], int(r["answer"])))
        res["mmlu_acc"] = round(score_mc_choices(model, tok, ex, device, pad_len=384), 4)
        print(f"  MMLU (n={len(ex)}): {res['mmlu_acc']*100:.1f}%", flush=True)
    except Exception as e:
        print(f"  MMLU skipped: {e}", flush=True)
    return res


def eval_gsm8k(generator: BatchedTPUGenerator, tok: MiniAgentTokenizer, n_samples: int = 200) -> Dict[str, float]:
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{n_samples}]")
    gt_vals = []
    cot_tasks, tool_tasks = [], []
    calc_tool = [ALL_TOOL_SCHEMAS["calculator"]]
    for row in ds:
        q = row["question"].strip()
        gt_vals.append(float(row["answer"].split("####")[-1].strip().replace(",", "")))
        cot_tasks.append({"prompt_messages": [{"role": "user", "content": q}], "tools": None})
        tool_tasks.append({"prompt_messages": [{"role": "user", "content": q}], "tools": calc_tool})

    cot_states = run_multiturn_agent_batch(generator, tok, cot_tasks, max_tool_turns=0, max_new_tokens=256, temperature=0.0)
    cot_correct, cot_think = 0, 0
    for st, gtv in zip(cot_states, gt_vals):
        txt = st["assistant_texts"][-1] if st["assistant_texts"] else ""
        th, _ = extract_think_and_response(txt)
        if th and len(th) >= 15:
            cot_think += 1
        pred = extract_final_math_number(txt)
        if pred is not None and abs(pred - gtv) <= max(1e-3, 1e-4 * abs(gtv)):
            cot_correct += 1

    tool_states = run_multiturn_agent_batch(generator, tok, tool_tasks, max_tool_turns=2, max_new_tokens=256, temperature=0.0)
    tool_correct, tool_used = 0, 0
    for st, gtv in zip(tool_states, gt_vals):
        txt = st["assistant_texts"][-1] if st["assistant_texts"] else ""
        if st["tool_calls_made"]:
            tool_used += 1
        pred = extract_final_math_number(txt)
        if pred is not None and abs(pred - gtv) <= max(1e-3, 1e-4 * abs(gtv)):
            tool_correct += 1

    res = {
        "gsm8k_cot_acc": round(cot_correct / len(gt_vals), 4),
        "gsm8k_cot_think_rate": round(cot_think / len(gt_vals), 4),
        "gsm8k_tool_acc": round(tool_correct / len(gt_vals), 4),
        "gsm8k_tool_usage_rate": round(tool_used / len(gt_vals), 4),
    }
    print(
        f"  GSM8K (n={len(gt_vals)}): CoT={res['gsm8k_cot_acc']*100:.1f}% (think={res['gsm8k_cot_think_rate']*100:.0f}%) "
        f"| +Calculator={res['gsm8k_tool_acc']*100:.1f}% (used={res['gsm8k_tool_usage_rate']*100:.0f}%)",
        flush=True,
    )
    return res


def eval_bfcl_v4_single_turn(generator: BatchedTPUGenerator, tok: MiniAgentTokenizer) -> Dict[str, float]:
    """100% Zero-Shot Official BFCL v4 Single-Turn & Irrelevance Evaluation (n=300)."""
    rows = load_bfcl_single_turn_eval(n_simple=100, n_parallel=50, n_live=50, n_irrel=100)
    tasks = [{"prompt_messages": [{"role": "user", "content": r["user_message"]}], "tools": r["tools"]} for r in rows]
    states = run_multiturn_agent_batch(generator, tok, tasks, max_tool_turns=0, max_new_tokens=256, temperature=0.0)

    by_cat: Dict[str, List[float]] = {}
    name_hits_tool, n_tool, valid_json_tool = 0, 0, 0
    for r, st in zip(rows, states):
        txt = st["assistant_texts"][0] if st["assistant_texts"] else ""
        calls, bad = parse_tool_calls(txt)
        exact, name_ok = score_bfcl_single_turn(calls, r["ground_truth"], r["should_abstain"])
        if not r["should_abstain"]:
            n_tool += 1
            if bad == 0 and len(calls) > 0:
                valid_json_tool += 1
            if name_ok:
                name_hits_tool += 1
        elif bad > 0:
            exact = False
        by_cat.setdefault(r["category"], []).append(float(exact))

    overall = float(np.mean([v for vals in by_cat.values() for v in vals]))
    res = {
        "bfcl_v4_st_overall": round(overall, 4),
        "bfcl_v4_simple_python": round(float(np.mean(by_cat.get("simple_python", [0.0]))), 4),
        "bfcl_v4_parallel": round(float(np.mean(by_cat.get("parallel", [0.0]))), 4),
        "bfcl_v4_live_simple": round(float(np.mean(by_cat.get("live_simple", [0.0]))), 4),
        "bfcl_v4_irrelevance": round(float(np.mean(by_cat.get("irrelevance", [0.0]))), 4),
        "bfcl_v4_st_json_valid": round(valid_json_tool / max(1, n_tool), 4),
        "bfcl_v4_st_name_acc": round(name_hits_tool / max(1, n_tool), 4),
    }
    print(
        f"  Zero-Shot Official BFCL v4 Single-Turn (n={len(rows)}): Overall={res['bfcl_v4_st_overall']*100:.1f}% | "
        f"SimplePy={res['bfcl_v4_simple_python']*100:.1f}% | Parallel={res['bfcl_v4_parallel']*100:.1f}% | "
        f"Live={res['bfcl_v4_live_simple']*100:.1f}% | Irrelevance={res['bfcl_v4_irrelevance']*100:.1f}%",
        flush=True,
    )
    return res


def eval_standard_rl_benchmarks(generator: BatchedTPUGenerator, tok: MiniAgentTokenizer) -> Dict[str, Any]:
    """Strictly Held-Out Standard Benchmark Evaluation: Countdown, Reasoning-Gym, ALFWorld, BFCL v4 Multi-Turn, MBPP."""
    res: Dict[str, Any] = {}

    # 1. Countdown-3to4 (test[25000:25200], n=200)
    cd_n = len(CountdownRegistry.get_split("test"))
    cd_specs = [{"kind": "countdown", "split": "test", "idx": k} for k in range(cd_n)]
    _, _, cd_infos = run_benchmark_rollouts(generator, tok, cd_specs, max_new_tokens=256, temperature=0.0)
    res["countdown_acc"] = round(float(np.mean([i["correct"] for i in cd_infos])), 4)
    print(f"  Countdown-3to4 Test (n={cd_n}): {res['countdown_acc']*100:.1f}%", flush=True)

    # 2. Reasoning-Gym (seed=200000, 4 tasks x 40 = 160)
    rg_specs = [{"kind": "reasoning_gym", "rg_task": rt, "split": "test", "idx": k} for rt in RG_TASKS for k in range(40)]
    _, _, rg_infos = run_benchmark_rollouts(generator, tok, rg_specs, max_new_tokens=256, temperature=0.0)
    rg_by: Dict[str, List[float]] = {}
    for inf in rg_infos:
        rg_by.setdefault(inf["env"], []).append(inf["correct"])
    res["reasoning_gym_overall"] = round(float(np.mean([i["correct"] for i in rg_infos])), 4)
    res["reasoning_gym_by_task"] = {k: round(float(np.mean(v)), 4) for k, v in sorted(rg_by.items())}
    print(
        f"  Reasoning-Gym Test (n={len(rg_specs)}): Overall={res['reasoning_gym_overall']*100:.1f}% | {res['reasoning_gym_by_task']}",
        flush=True,
    )

    # 3. Official ALFWorld valid_seen (n=50) & valid_unseen (n=50), max_turns=25
    n_vs = min(50, len(ALFWorldRegistry.get_games("valid_seen")))
    n_vu = min(50, len(ALFWorldRegistry.get_games("valid_unseen")))
    aw_specs = (
        [{"kind": "alfworld", "split": "valid_seen", "idx": k, "max_turns": 25} for k in range(n_vs)]
        + [{"kind": "alfworld", "split": "valid_unseen", "idx": k, "max_turns": 25} for k in range(n_vu)]
    )
    aw_states, _, aw_infos = run_benchmark_rollouts(generator, tok, aw_specs, max_new_tokens=256, temperature=0.0)
    vs_acc = float(np.mean([i["correct"] for i in aw_infos[:n_vs]]))
    vu_acc = float(np.mean([i["correct"] for i in aw_infos[n_vs:]]))
    res["alfworld_valid_seen"] = round(vs_acc, 4)
    res["alfworld_valid_unseen"] = round(vu_acc, 4)
    res["alfworld_avg_turns"] = round(float(np.mean([len(s["assistant_texts"]) for s in aw_states])), 2)
    print(
        f"  Official ALFWorld (max 25 turns): valid_seen(n={n_vs})={vs_acc*100:.1f}% | "
        f"valid_unseen(n={n_vu})={vu_acc*100:.1f}% | avg_turns={res['alfworld_avg_turns']}",
        flush=True,
    )

    # 4. Official BFCL v4 Multi-Turn Held-Out Test (base[140:200], n=60)
    n_bfcl = len(BFCLRegistry.get_split("test"))
    bfcl_specs = [{"kind": "bfcl_multi_turn", "split": "test", "idx": k} for k in range(n_bfcl)]
    bfcl_states, _, bfcl_infos = run_benchmark_rollouts(generator, tok, bfcl_specs, max_new_tokens=256, temperature=0.0)
    res["bfcl_v4_mt_acc"] = round(float(np.mean([i["correct"] for i in bfcl_infos])), 4)
    res["bfcl_v4_mt_name_overlap"] = round(float(np.mean([i["name_overlap"] for i in bfcl_infos])), 4)
    res["bfcl_v4_mt_avg_turns"] = round(float(np.mean([len(s["assistant_texts"]) for s in bfcl_states])), 2)
    print(
        f"  Official BFCL v4 Multi-Turn Test (n={n_bfcl}): ExactStateAcc={res['bfcl_v4_mt_acc']*100:.1f}% | "
        f"FuncOverlap={res['bfcl_v4_mt_name_overlap']*100:.1f}% | avg_turns={res['bfcl_v4_mt_avg_turns']}",
        flush=True,
    )

    # 5. Official MBPP Test (test[:100], n=100, multi-turn Python sandbox up to 3 debug turns)
    n_mbpp = min(100, len(MBPPRegistry.get_split("test")))
    mbpp_specs = [{"kind": "mbpp_sandbox", "split": "test", "idx": k} for k in range(n_mbpp)]
    mbpp_states, _, mbpp_infos = run_benchmark_rollouts(generator, tok, mbpp_specs, max_new_tokens=256, temperature=0.0)
    res["mbpp_pass_at_1_sandbox"] = round(float(np.mean([i["correct"] for i in mbpp_infos])), 4)
    res["mbpp_avg_turns"] = round(float(np.mean([len(s["assistant_texts"]) for s in mbpp_states])), 2)
    print(
        f"  Official MBPP Sandbox Test (n={n_mbpp}): Pass@1(<=3 turns)={res['mbpp_pass_at_1_sandbox']*100:.1f}% | "
        f"avg_turns={res['mbpp_avg_turns']}",
        flush=True,
    )

    # Composite agentic benchmark average across the 5 held-out benchmark suites
    res["agentic_bench_macro_avg"] = round(
        float(
            np.mean([
                res["countdown_acc"],
                res["reasoning_gym_overall"],
                0.5 * (res["alfworld_valid_seen"] + res["alfworld_valid_unseen"]),
                res["bfcl_v4_mt_acc"],
                res["mbpp_pass_at_1_sandbox"],
            ])
        ),
        4,
    )
    print(f"  >>> Held-Out Standard Agentic Benchmark Macro Avg: {res['agentic_bench_macro_avg']*100:.1f}%", flush=True)
    return res


def run_qualitative_showcase(generator: BatchedTPUGenerator, tok: MiniAgentTokenizer, out_md: str):
    md = ["# MiniAgent-218M v2 Live Standard-Benchmark Qualitative Transcripts\n"]

    showcase_specs = [
        ("Official ALFWorld (`valid_unseen` #0)", {"kind": "alfworld", "split": "valid_unseen", "idx": 0, "max_turns": 25}),
        ("Official BFCL v4 Multi-Turn (`base[140]`)", {"kind": "bfcl_multi_turn", "split": "test", "idx": 0}),
        ("Official MBPP Sandbox Debugging (`test[0]`)", {"kind": "mbpp_sandbox", "split": "test", "idx": 0}),
        ("Official Countdown-3to4 (`test[25000]`)", {"kind": "countdown", "split": "test", "idx": 0}),
        ("Official Reasoning-Gym Knights & Knaves (`seed=200000`)", {"kind": "reasoning_gym", "rg_task": "knights_knaves", "split": "test", "idx": 0}),
    ]
    for idx, (title, spec) in enumerate(showcase_specs, 1):
        states, rews, infos = run_benchmark_rollouts(generator, tok, [spec], max_new_tokens=256, temperature=0.0)
        st, r, inf = states[0], rews[0], infos[0]
        md.append(f"## {idx}. {title} — reward={r:.2f}, success={bool(inf['correct'])}\n")
        for m in st["messages"]:
            content = m["content"]
            if len(content) > 1200:
                content = content[:1200] + "\n...[truncated]..."
            md.append(f"**{m['role'].upper()}:**\n```\n{content}\n```\n")
        md.append("---\n")

    # 6. Zero-shot BFCL v4 Irrelevance Abstention check
    irrel_rows = [r for r in load_bfcl_single_turn_eval(n_simple=1, n_parallel=1, n_live=1, n_irrel=3) if r["should_abstain"]]
    r0 = irrel_rows[0]
    st_ir = run_multiturn_agent_batch(
        generator, tok, [{"prompt_messages": [{"role": "user", "content": r0["user_message"]}], "tools": r0["tools"]}],
        max_tool_turns=0, max_new_tokens=256, temperature=0.0,
    )[0]
    md.append(f"## 6. Official BFCL v4 Irrelevance Abstention (`{r0['id']}`)\n")
    md.append(f"**USER:** {r0['user_message']}\n**ASSISTANT:**\n```\n{st_ir['assistant_texts'][-1]}\n```\n")

    with open(out_md, "w") as f:
        f.write("\n".join(md))
    print(f"Saved qualitative transcripts -> {out_md}", flush=True)


def generate_plots(logs_dir: str, eval_results: dict) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def load_jsonl(p):
        return [json.loads(l) for l in open(p)] if os.path.exists(p) else []

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    s1 = [r for r in load_jsonl(os.path.join(logs_dir, "stage1_base.jsonl")) if "event" not in r]
    s2 = [r for r in load_jsonl(os.path.join(logs_dir, "stage2_midtrain.jsonl")) if "event" not in r]
    if s1:
        axes[0, 0].plot([r["tokens_seen_B"] for r in s1], [r["loss"] for r in s1], label="Stage 1 Base (T=1024, B=20)")
    if s2:
        axes[0, 0].plot([r["tokens_seen_B"] for r in s2], [r["loss"] for r in s2], label="Stage 2 Midtrain+Decay (T=2048, B=10)")
    axes[0, 0].set_title("Pre-training & Mid-training Loss (Muon+AdamW)")
    axes[0, 0].set_xlabel("Tokens Seen (Billions)")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    s3 = [r for r in load_jsonl(os.path.join(logs_dir, "stage3_sft.jsonl")) if "event" not in r]
    s3_ev = [r for r in load_jsonl(os.path.join(logs_dir, "stage3_sft.jsonl")) if r.get("event") in ("eval", "final_eval")]
    if s3:
        axes[0, 1].plot([r["step"] for r in s3], [r["loss"] for r in s3], label="SFT v2 Train Loss")
    if s3_ev:
        axes[0, 1].plot([r["step"] for r in s3_ev], [r["val_loss"] for r in s3_ev], "o-", label="SFT v2 Val Loss")
    axes[0, 1].set_title("Stage 3 Agentic SFT v2 Loss")
    axes[0, 1].set_xlabel("Step")
    axes[0, 1].set_ylabel("Assistant-Masked Loss")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    s4 = [r for r in load_jsonl(os.path.join(logs_dir, "stage4_grpo.jsonl")) if "mean_reward" in r]
    s4_val = [r for r in load_jsonl(os.path.join(logs_dir, "stage4_grpo.jsonl")) if r.get("event") == "val"]
    if s4:
        axes[1, 0].plot([r["step"] for r in s4], [r["mean_reward"] for r in s4], alpha=0.3, label="Train Step Reward")
        axes[1, 0].plot([r["step"] for r in s4], [r["moving_reward"] for r in s4], linewidth=2, label="20-Step Moving Avg")
    if s4_val:
        axes[1, 0].plot([r["step"] for r in s4_val], [r["val_env_acc"] for r in s4_val], "s-", linewidth=2, label="Held-Out Benchmark Val Acc")
    axes[1, 0].set_title("Stage 4 Pure On-Policy Standard-Benchmark DAPO-GRPO (7h)")
    axes[1, 0].set_xlabel("GRPO Step")
    axes[1, 0].set_ylabel("Reward / Held-Out Benchmark Acc")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    stages = [k for k in eval_results.keys() if "agentic_bench_macro_avg" in eval_results[k]]
    metrics = [
        ("gsm8k_cot_acc", "GSM8K"),
        ("countdown_acc", "Countdown"),
        ("reasoning_gym_overall", "ReasGym"),
        ("bfcl_v4_st_overall", "BFCL-ST"),
        ("bfcl_v4_mt_acc", "BFCL-MT"),
        ("alfworld_valid_unseen", "ALFWorld-U"),
        ("mbpp_pass_at_1_sandbox", "MBPP"),
    ]
    x = np.arange(len(metrics))
    w = 0.78 / max(1, len(stages))
    for i, stg in enumerate(stages):
        vals = [eval_results[stg].get(m[0], 0.0) * 100.0 for m in metrics]
        axes[1, 1].bar(x + (i - (len(stages) - 1) / 2) * w, vals, width=w, label=stg)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([m[1] for m in metrics], rotation=15)
    axes[1, 1].set_ylabel("Accuracy (%)")
    axes[1, 1].set_title("Standard Open-Source Benchmark Gains Across Stages")
    axes[1, 1].grid(True, axis="y", alpha=0.3)
    axes[1, 1].legend()

    plt.tight_layout()
    out_png = os.path.join(logs_dir, "training_and_eval_summary.png")
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved summary plot -> {out_png}", flush=True)
    return out_png


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Pairs of name=path")
    parser.add_argument("--shards_root", type=str, default=os.path.expanduser("~/data/miniagent/data/shards"))
    parser.add_argument("--logs_dir", type=str, default=os.path.expanduser("~/data/miniagent/logs"))
    parser.add_argument("--gsm8k_n", type=int, default=200)
    parser.add_argument("--gen_batch_size", type=int, default=128)
    parser.add_argument("--wandb_project", type=str, default="miniagent-218m-torchtpu")
    parser.add_argument("--wandb_group", type=str, default="miniagent-218m-v2")
    parser.add_argument("--wandb_run_id", type=str, default="miniagent218m_v2_stage5_eval")
    args = parser.parse_args()

    os.makedirs(args.logs_dir, exist_ok=True)
    device = torch.device("tpu")
    tok = MiniAgentTokenizer()
    all_results: Dict[str, Any] = {}

    wb_run = None
    if wandb is not None and args.wandb_project:
        os.makedirs(os.path.expanduser("~/data/miniagent/wandb"), exist_ok=True)
        wb_run = wandb.init(
            project=args.wandb_project,
            group=args.wandb_group,
            name="stage5_eval_summary",
            id=args.wandb_run_id,
            resume="allow",
            dir=os.path.expanduser("~/data/miniagent/wandb"),
        )
        print(f"[W&B] Stage 5 Eval URL: {wb_run.url}", flush=True)

    for spec in args.checkpoints:
        name, ckpt_path = spec.split("=", 1)
        if not os.path.exists(ckpt_path):
            print(f"[SKIP] {name}: {ckpt_path} not found", flush=True)
            continue
        t0 = time.time()
        print(f"\n================ EVALUATING {name} ({ckpt_path}) ================", flush=True)
        model, extra = load_checkpoint(ckpt_path, device, max_seq_len=2048)
        res: Dict[str, Any] = {"checkpoint": ckpt_path, "extra": {k: v for k, v in extra.items() if k != "cursor_state"}}

        res["ppl"] = eval_val_ppl(model, args.shards_root, device)
        print(f"  Val PPL: {res['ppl']}", flush=True)

        res.update(eval_zero_shot_benchmarks(model, tok, device))

        if any(k in name for k in ["sft", "grpo", "midtrain"]):
            gen = BatchedTPUGenerator(model, device=device, batch_size=args.gen_batch_size, prefill_len=1152, max_new_tokens=256)
            res.update(eval_gsm8k(gen, tok, n_samples=args.gsm8k_n))
            res.update(eval_bfcl_v4_single_turn(gen, tok))
            res.update(eval_standard_rl_benchmarks(gen, tok))
            if name == args.checkpoints[-1].split("=", 1)[0]:
                run_qualitative_showcase(gen, tok, os.path.join(args.logs_dir, "qualitative_transcripts.md"))

        res["eval_time_sec"] = round(time.time() - t0, 1)
        all_results[name] = res
        del model
        torch.accelerator.synchronize()

    out_json = os.path.join(args.logs_dir, "eval_results.json")
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2)
    out_png = generate_plots(args.logs_dir, all_results)

    if wb_run is not None:
        cols = [
            "stage", "fineweb_ppl", "hellaswag", "piqa", "arc_easy", "arc_challenge", "mmlu",
            "gsm8k_cot", "gsm8k_tool", "countdown", "reasoning_gym",
            "bfcl_v4_st_overall", "bfcl_v4_irrel", "bfcl_v4_mt", "alfworld_seen", "alfworld_unseen", "mbpp", "bench_macro_avg",
        ]
        tbl = wandb.Table(columns=cols)
        for stg, r in all_results.items():
            tbl.add_data(
                stg,
                r.get("ppl", {}).get("fineweb_edu_ppl"),
                r.get("hellaswag_acc"),
                r.get("piqa_acc"),
                r.get("arc_easy_acc"),
                r.get("arc_challenge_acc"),
                r.get("mmlu_acc"),
                r.get("gsm8k_cot_acc"),
                r.get("gsm8k_tool_acc"),
                r.get("countdown_acc"),
                r.get("reasoning_gym_overall"),
                r.get("bfcl_v4_st_overall"),
                r.get("bfcl_v4_irrelevance"),
                r.get("bfcl_v4_mt_acc"),
                r.get("alfworld_valid_seen"),
                r.get("alfworld_valid_unseen"),
                r.get("mbpp_pass_at_1_sandbox"),
                r.get("agentic_bench_macro_avg"),
            )
            flat_log = {f"eval/{stg}/{k}": v for k, v in r.items() if isinstance(v, (int, float))}
            for pk, pv in r.get("ppl", {}).items():
                flat_log[f"eval/{stg}/{pk}"] = pv
            for rk, rv in r.get("reasoning_gym_by_task", {}).items():
                flat_log[f"eval/{stg}/{rk}"] = rv
            wb_run.log(flat_log)
        wb_run.log({
            "eval/stage_comparison_table": tbl,
            "eval/summary_plot": wandb.Image(out_png),
        })
    if wb_run is not None:
        wb_run.finish()
    from benchmark_envs import ALFWorldWorkerPool
    if ALFWorldWorkerPool._singleton is not None:
        ALFWorldWorkerPool._singleton.close()
    print(f"\n=== ALL EVALUATIONS COMPLETE -> {out_json} ===", flush=True)


if __name__ == "__main__":
    main()
