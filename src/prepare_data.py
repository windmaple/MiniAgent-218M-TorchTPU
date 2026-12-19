#!/usr/bin/env python3
"""Parallel data preparation for randomly-initialized Gemma 3 270M (Zero-Sudoku anti-contamination).

Outputs everything under ~/data/sudoku_gemma3_270m/:
  - shards/{fineweb_edu,cosmopedia,finemath,code,synthetic_csp}/train_*.bin + val.bin (uint32 for 262,144 vocab)
  - sft/{train_x,train_y,val_x,val_y}.npy (packed 2048-token assistant-masked SFT, int32)
"""
import argparse
import json
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset

from csp_envs import (
    CSP_ENV_FAMILIES,
    fmt_tool_call,
    fmt_tool_resp,
    make_csp_env,
)
from tokenizer_utils import (
    EOT_TOKEN,
    IM_END_TOKEN,
    IM_START_TOKEN,
    encode_text,
    format_chat,
    format_system_prompt,
    load_gemma3_tokenizer,
    sanitize_token_ids,
)

SHARD_SIZE = 50_000_000  # 50M tokens per shard (200 MB uint32 for 262,144 Gemma 3 vocab)
BASE_DIR = os.path.expanduser("~/data/sudoku_gemma3_270m")
SHARDS_DIR = os.path.join(BASE_DIR, "shards")
SFT_DIR = os.path.join(BASE_DIR, "sft")


def write_shard(path: str, arr: np.ndarray):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        arr.astype(np.uint32).tofile(f)
    os.replace(tmp, path)


def tokenize_stream(
    domain: str,
    text_iter,
    target_tokens: int,
    val_tokens: int = 0,
    batch_docs: int = 1024,
):
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = "16"
    tok = load_gemma3_tokenizer()
    eot = tok.convert_tokens_to_ids(EOT_TOKEN)

    out_dir = os.path.join(SHARDS_DIR, domain)
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("total_train_tokens", 0) >= target_tokens * 0.98:
            print(f"[{domain}] Already complete ({meta['total_train_tokens']/1e6:.1f}M tokens). Skipping.", flush=True)
            return meta

    t0 = time.time()
    val_done = (val_tokens == 0)
    val_buf = np.empty(val_tokens, dtype=np.uint32) if val_tokens > 0 else None
    val_pos = 0

    shard_buf = np.empty(SHARD_SIZE, dtype=np.uint32)
    shard_pos = 0
    shard_idx = 0
    train_written = 0
    docs_seen = 0
    docs_filtered = 0
    last_log = t0
    batch = []

    def flush_batch(texts):
        nonlocal val_done, val_pos, shard_pos, shard_idx, train_written, docs_seen, last_log
        encoded = [
            sanitize_token_ids(ids, tok.unk_token_id)
            for ids in tok(texts, add_special_tokens=False)["input_ids"]
        ]
        docs_seen += len(texts)
        total_len = sum(len(x) + 1 for x in encoded)
        flat = np.empty(total_len, dtype=np.uint32)
        p = 0
        for seq in encoded:
            n = len(seq)
            if n > 0:
                flat[p : p + n] = seq
                p += n
            flat[p] = eot
            p += 1
        flat = flat[:p]

        cursor = 0
        if not val_done:
            need = val_tokens - val_pos
            take = min(need, len(flat) - cursor)
            val_buf[val_pos : val_pos + take] = flat[cursor : cursor + take]
            val_pos += take
            cursor += take
            if val_pos >= val_tokens:
                write_shard(os.path.join(out_dir, "val.bin"), val_buf)
                val_done = True
                print(f"[{domain}] Wrote val.bin ({val_tokens/1e6:.1f}M tok) in {time.time()-t0:.1f}s", flush=True)

        while cursor < len(flat) and train_written < target_tokens:
            rem_target = target_tokens - train_written
            rem_shard = SHARD_SIZE - shard_pos
            take = min(len(flat) - cursor, rem_shard, rem_target)
            shard_buf[shard_pos : shard_pos + take] = flat[cursor : cursor + take]
            shard_pos += take
            cursor += take
            train_written += take

            if shard_pos == SHARD_SIZE:
                write_shard(os.path.join(out_dir, f"train_{shard_idx:04d}.bin"), shard_buf)
                shard_idx += 1
                shard_pos = 0

        now = time.time()
        if now - last_log >= 25.0:
            rate = (train_written + (val_pos if val_tokens else 0)) / max(1e-3, now - t0) / 1e6
            print(
                f"[{domain}] train={train_written/1e6:7.1f}M / {target_tokens/1e6:.0f}M "
                f"| shards={shard_idx} | docs={docs_seen:,} (filtered={docs_filtered}) | {rate:.2f}M tok/s",
                flush=True,
            )
            last_log = now

    for text in text_iter:
        if not text or len(text) < 50:
            continue
        # STRICT ANTI-CONTAMINATION: filter out any document mentioning sudoku!
        if "sudoku" in text.lower():
            docs_filtered += 1
            continue
        batch.append(text)
        if len(batch) >= batch_docs:
            flush_batch(batch)
            batch.clear()
            if train_written >= target_tokens:
                break

    if batch and train_written < target_tokens:
        flush_batch(batch)
        batch.clear()

    if shard_pos > 1_000_000:
        write_shard(os.path.join(out_dir, f"train_{shard_idx:04d}.bin"), shard_buf[:shard_pos])
        shard_idx += 1

    elapsed = time.time() - t0
    meta = {
        "domain": domain,
        "num_train_shards": shard_idx,
        "total_train_tokens": int(train_written),
        "val_tokens": int(val_pos if val_done else 0),
        "docs_seen": int(docs_seen),
        "docs_filtered_sudoku": int(docs_filtered),
        "elapsed_sec": round(elapsed, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{domain}] DONE! {train_written/1e6:.1f}M train tok ({shard_idx} shards, filtered={docs_filtered}) in {elapsed:.1f}s", flush=True)
    return meta


def iter_fineweb_edu():
    ds = load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True)
    for row in ds:
        yield row.get("text", "")


def iter_cosmopedia():
    ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
    for row in ds:
        yield row.get("text", "")


def iter_finemath():
    for cfg in ["finemath-4plus", "infiwebmath-4plus"]:
        ds = load_dataset("HuggingFaceTB/finemath", cfg, split="train", streaming=True)
        for row in ds:
            yield row.get("text", "")


def iter_code():
    allowed_langs = {"Python", "JSON", "Markdown", "JavaScript", "TypeScript", "Shell", "SQL", "YAML"}
    try:
        ds_cf = load_dataset("m-a-p/CodeFeedback-Filtered-Instruction", split="train", streaming=True)
        for row in ds_cf:
            q = (row.get("query") or "").strip()
            a = (row.get("answer") or "").strip()
            if q and a:
                yield f"Question:\n{q}\n\nSolution:\n{a}"
    except Exception as e:
        print(f"[code] CodeFeedback note: {e}", flush=True)

    try:
        ds_st = load_dataset("bigcode/the-stack-smol-xl", split="train", streaming=True)
        for row in ds_st:
            lang = row.get("lang", "")
            size = row.get("size", 0) or 0
            if lang in allowed_langs and 100 <= size <= 40000:
                content = row.get("content", "")
                if content:
                    yield f"# Language: {lang}\n{content}"
    except Exception as e:
        print(f"[code] the-stack-smol-xl note: {e}", flush=True)


# ============================================================
# Synthetic Non-Sudoku CSP Deductive Trace Generator
# ============================================================

def _generate_csp_trajectory_messages(family: str, seed: int, include_error_recovery: bool = False) -> Tuple[List[Dict[str, str]], List[dict]]:
    rng = random.Random(seed)
    env = make_csp_env(family, seed=seed, difficulty=rng.choice(["easy", "medium"]))
    msgs = env.prompt_messages()
    tools = env.tool_schema

    did_error = False
    for turn in range(env.max_turns):
        if family == "minesweeper":
            moves = env.deducible_moves()
            if not moves:
                break
            r, c, label, reason = moves[0]
            call_args = {"row": r, "col": c, "label": label}
            tool_name = "mark"
            assistant_txt = f"<think>\n{reason}\n</think>\n{fmt_tool_call(tool_name, call_args)}"
            resp, done = env.step(call_args)
            msgs.append({"role": "assistant", "content": assistant_txt})
            msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
            if done:
                msgs.append({"role": "assistant", "content": f"<think>\nThe cell (R{r},C{c}) has been verified as {label}.\n</think>\nDone: (R{r},C{c}) is {label}."})
                break
        elif family == "graph_coloring":
            mv = env.expert_next_move()
            if mv is None:
                break
            u, col, reason = mv
            # Optional error-recovery turn so model learns to read tool errors and self-correct!
            if include_error_recovery and not did_error and rng.random() < 0.2:
                bad_cols = [env.colors[v] for v in env.adj[u] if env.colors[v] > 0]
                if bad_cols:
                    did_error = True
                    bad_c = bad_cols[0]
                    bad_args = {"node": u, "color": bad_c}
                    resp, _ = env.step(bad_args)
                    msgs.append({"role": "assistant", "content": f"<think>\nTry assigning color {bad_c} to node {u}.\n</think>\n{fmt_tool_call('assign', bad_args)}"})
                    msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
                    reason = f"Previous color {bad_c} conflicted with a neighbor. Re-checking: " + reason

            call_args = {"node": u, "color": col}
            resp, done = env.step(call_args)
            msgs.append({"role": "assistant", "content": f"<think>\n{reason}\n</think>\n{fmt_tool_call('assign', call_args)}"})
            msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
            if done:
                msgs.append({"role": "assistant", "content": "<think>\nAll nodes are validly colored with zero neighbor conflicts.\n</think>\nPuzzle solved!"})
                break
        else:
            mv = env.expert_next_move()
            if mv is None:
                break
            r, c, val, reason = mv
            if include_error_recovery and not did_error and rng.random() < 0.18:
                # Pick a value already in row r-1 to trigger realistic error feedback
                used_in_row = [x for x in env.board[r - 1] if x > 0]
                if used_in_row:
                    did_error = True
                    bad_v = used_in_row[0]
                    bad_args = {"row": r, "col": c, "value": bad_v}
                    resp, _ = env.step(bad_args)
                    msgs.append({"role": "assistant", "content": f"<think>\nTry placing {bad_v} at (R{r},C{c}).\n</think>\n{fmt_tool_call('place', bad_args)}"})
                    msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
                    reason = f"Error feedback showed {bad_v} violates a constraint. Re-evaluating carefully: " + reason

            call_args = {"row": r, "col": c, "value": val}
            resp, done = env.step(call_args)
            msgs.append({"role": "assistant", "content": f"<think>\n{reason}\n</think>\n{fmt_tool_call('place', call_args)}"})
            msgs.append({"role": "tool", "content": fmt_tool_resp(resp)})
            if done:
                msgs.append({"role": "assistant", "content": "<think>\nAll cells are filled and all constraints are verified.\n</think>\nPuzzle solved!"})
                break
    return msgs, tools


def _gen_synthetic_csp_shard(args):
    shard_idx, target_tokens, base_seed = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = load_gemma3_tokenizer()
    eot = tok.convert_tokens_to_ids(EOT_TOKEN)
    rng = random.Random(base_seed + shard_idx * 1_000_003)

    # Weight grid_set_ops (4x4..9x9) + grid_set_ops_sparse (6x6 & 9x9, 24..44 blanks) heavily!
    weights = {
        "grid_set_ops": 0.26,
        "grid_set_ops_sparse": 0.24,
        "futoshiki": 0.14,
        "kenken": 0.14,
        "graph_coloring": 0.10,
        "skyscrapers": 0.06,
        "minesweeper": 0.06,
    }
    fams = list(weights.keys())
    probs = [weights[f] for f in fams]

    buf = np.empty(target_tokens, dtype=np.uint32)
    pos = 0
    docs = 0
    while pos < target_tokens:
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = _generate_csp_trajectory_messages(fam, seed, include_error_recovery=(rng.random() < 0.12))
        text = format_chat(msgs, tools=tools, add_generation_prompt=False)
        ids = encode_text(tok, text)
        n = min(len(ids), target_tokens - pos)
        buf[pos : pos + n] = ids[:n]
        pos += n
        if pos < target_tokens:
            buf[pos] = eot
            pos += 1
        docs += 1

    out_dir = os.path.join(SHARDS_DIR, "synthetic_csp")
    os.makedirs(out_dir, exist_ok=True)
    if shard_idx < 0:
        write_shard(os.path.join(out_dir, "val.bin"), buf)
    else:
        write_shard(os.path.join(out_dir, f"train_{shard_idx:04d}.bin"), buf)
    return shard_idx, pos, docs


def build_synthetic_csp_shards(n_train_shards: int = 12, val_tokens: int = 10_000_000):
    out_dir = os.path.join(SHARDS_DIR, "synthetic_csp")
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("num_train_shards", 0) >= n_train_shards:
            print(f"[synthetic_csp] Already complete ({meta['total_train_tokens']/1e6:.1f}M tok). Skipping.", flush=True)
            return meta

    t0 = time.time()
    jobs = [(-1, val_tokens, 900000)] + [(i, SHARD_SIZE, 100000) for i in range(n_train_shards)]
    workers = min(len(jobs), max(1, (os.cpu_count() or 16) // 2))
    print(f"[synthetic_csp] Generating {n_train_shards}x{SHARD_SIZE//1_000_000}M train + {val_tokens/1e6:.0f}M val tokens across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_gen_synthetic_csp_shard, jobs))
    total_train = sum(pos for idx, pos, _ in res if idx >= 0)
    total_docs = sum(docs for _, _, docs in res)
    meta = {
        "domain": "synthetic_csp",
        "num_train_shards": n_train_shards,
        "total_train_tokens": int(total_train),
        "val_tokens": int(val_tokens),
        "docs_seen": int(total_docs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[synthetic_csp] DONE! {total_train/1e6:.1f}M train tok ({total_docs:,} episodes) in {time.time()-t0:.1f}s", flush=True)
    return meta


# ============================================================
# Stage 3 Assistant-Masked SFT Dataset Builder (Zero Sudoku!)
# ============================================================

def _gen_sft_chunk(args):
    chunk_id, n_episodes, base_seed, seq_len = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = load_gemma3_tokenizer()
    rng = random.Random(base_seed + chunk_id * 99991)

    weights = {
        "grid_set_ops": 0.26,
        "grid_set_ops_sparse": 0.26,
        "futoshiki": 0.14,
        "kenken": 0.14,
        "graph_coloring": 0.08,
        "skyscrapers": 0.06,
        "minesweeper": 0.06,
    }
    fams = list(weights.keys())
    probs = [weights[f] for f in fams]

    # Build (input_ids, target_ids) sequences with assistant-only loss masking (-100 elsewhere)
    seqs_x, seqs_y = [], []
    cur_x: List[int] = []
    cur_y: List[int] = []

    im_start = tok.convert_tokens_to_ids(IM_START_TOKEN)
    im_end = tok.convert_tokens_to_ids(IM_END_TOKEN)
    eot = tok.convert_tokens_to_ids(EOT_TOKEN)

    for _ in range(n_episodes):
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = _generate_csp_trajectory_messages(fam, seed, include_error_recovery=(rng.random() < 0.22))

        # Tokenize message by message to create exact assistant-only mask with UNIFIED <tools> formatting!
        ep_ids: List[int] = []
        ep_mask: List[bool] = []
        sys_added = False
        nl_ids = encode_text(tok, "\n")
        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "system" and tools and not sys_added:
                sys_added = True
                content = format_system_prompt(tools=tools, custom_system=content)
            header_ids = [im_start] + encode_text(tok, f"{role}\n")
            body_ids = encode_text(tok, content)
            tail_ids = [im_end] + nl_ids
            ep_ids.extend(header_ids)
            ep_mask.extend([False] * len(header_ids))
            ep_ids.extend(body_ids)
            ep_mask.extend([role == "assistant"] * len(body_ids))
            ep_ids.extend(tail_ids)
            # Supervise <end_of_turn> for assistant turns so model learns to stop cleanly!
            ep_mask.extend([role == "assistant"] * len(tail_ids))

        ep_ids.append(eot)
        ep_mask.append(False)

        if len(ep_ids) > seq_len + 1:
            ep_ids = ep_ids[: seq_len + 1]
            ep_mask = ep_mask[: seq_len + 1]

        x_part = ep_ids[:-1]
        y_part = [tid if m else -100 for tid, m in zip(ep_ids[1:], ep_mask[1:])]

        if len(cur_x) + len(x_part) > seq_len:
            if len(cur_x) >= seq_len // 2:
                pad_n = seq_len - len(cur_x)
                seqs_x.append(cur_x + [eot] * pad_n)
                seqs_y.append(cur_y + [-100] * pad_n)
            cur_x, cur_y = [], []

        cur_x.extend(x_part)
        cur_y.extend(y_part)

    if len(cur_x) >= seq_len // 2:
        pad_n = seq_len - len(cur_x)
        seqs_x.append(cur_x + [eot] * pad_n)
        seqs_y.append(cur_y + [-100] * pad_n)

    return np.asarray(seqs_x, dtype=np.int32), np.asarray(seqs_y, dtype=np.int32)


def build_sft_dataset(n_train_episodes: int = 120_000, n_val_episodes: int = 2_000, seq_len: int = 2048):
    os.makedirs(SFT_DIR, exist_ok=True)
    if os.path.exists(os.path.join(SFT_DIR, "train_x.npy")) and os.path.exists(os.path.join(SFT_DIR, "val_x.npy")):
        print("[SFT] Dataset already exists. Skipping.", flush=True)
        return

    t0 = time.time()
    workers = min(32, max(1, (os.cpu_count() or 16) // 2))
    per_w = n_train_episodes // workers
    train_jobs = [(i, per_w, 500000, seq_len) for i in range(workers)]
    print(f"[SFT] Generating {n_train_episodes:,} non-Sudoku interactive CSP SFT episodes across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_gen_sft_chunk, train_jobs))
    train_x = np.concatenate([p[0] for p in parts], axis=0)
    train_y = np.concatenate([p[1] for p in parts], axis=0)

    # Val split with strictly disjoint seed range!
    val_x, val_y = _gen_sft_chunk((0, n_val_episodes, 8_000_000, seq_len))

    np.save(os.path.join(SFT_DIR, "train_x.npy"), train_x)
    np.save(os.path.join(SFT_DIR, "train_y.npy"), train_y)
    np.save(os.path.join(SFT_DIR, "val_x.npy"), val_x)
    np.save(os.path.join(SFT_DIR, "val_y.npy"), val_y)
    meta = {
        "train_seqs": int(len(train_x)),
        "val_seqs": int(len(val_x)),
        "seq_len": seq_len,
        "train_tokens_M": round(train_x.size / 1e6, 2),
        "supervised_ratio": round(float((train_y != -100).mean()), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(SFT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[SFT] DONE! {meta}", flush=True)


def run_web_domain(spec):
    domain, target_tokens, val_tokens = spec
    iters = {
        "fineweb_edu": iter_fineweb_edu,
        "cosmopedia": iter_cosmopedia,
        "finemath": iter_finemath,
        "code": iter_code,
    }
    return tokenize_stream(domain, iters[domain](), target_tokens, val_tokens=val_tokens)


def main():
    global BASE_DIR, SHARDS_DIR, SFT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="all", choices=["all", "web", "csp", "sft"])
    parser.add_argument("--base_dir", type=str, default=BASE_DIR)
    parser.add_argument("--n_csp_shards", type=int, default=32, help="Number of 50M-token synthetic CSP shards (32 = 1.6B tok)")
    parser.add_argument("--n_sft_episodes", type=int, default=120_000)
    args = parser.parse_args()

    BASE_DIR = os.path.expanduser(args.base_dir)
    SHARDS_DIR = os.path.join(BASE_DIR, "shards")
    SFT_DIR = os.path.join(BASE_DIR, "sft")

    # Pre-download tokenizer once
    load_gemma3_tokenizer()

    if args.only in ("all", "csp"):
        build_synthetic_csp_shards(n_train_shards=args.n_csp_shards, val_tokens=10_000_000)

    if args.only in ("all", "sft"):
        build_sft_dataset(n_train_episodes=args.n_sft_episodes, n_val_episodes=2_500, seq_len=2048)

    if args.only in ("all", "web"):
        specs = [
            ("fineweb_edu", 2_500_000_000, 10_000_000),
            ("cosmopedia",    900_000_000,  5_000_000),
            ("finemath",      800_000_000,  5_000_000),
            ("code",          300_000_000,  2_000_000),
        ]
        print(f"[web] Starting parallel tokenization for {[s[0] for s in specs]}...", flush=True)
        with ProcessPoolExecutor(max_workers=len(specs)) as ex:
            results = list(ex.map(run_web_domain, specs))
        print("\n=== WEB SHARDS COMPLETE ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
