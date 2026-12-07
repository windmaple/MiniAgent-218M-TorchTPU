#!/usr/bin/env python3
"""Parallel data preparation for MiniAgent General (Zero-Sudoku, Zero-Wordle, Zero-FrozenLake!).

Outputs everything under ~/data/general_agent/:
  - wordlists.json (strict train/eval disjoint English vocabulary)
  - shards/{fineweb_edu,cosmopedia,finemath,code,synthetic_general}/train_*.bin + val.bin
  - sft/{train_x,train_y,val_x,val_y}.npy (packed 2048-token assistant-masked SFT, unified chat format!)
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

from general_envs import (
    DEFAULT_ENV_WEIGHTS,
    generate_expert_trajectory,
)
from tokenizer_utils import MiniAgentTokenizer
from word_lists import load_wordlists

SHARD_SIZE = 100_000_000  # 100M tokens per shard (200 MB uint16)
BASE_DIR = os.path.expanduser("~/data/general_agent")
SHARDS_DIR = os.path.join(BASE_DIR, "shards")
SFT_DIR = os.path.join(BASE_DIR, "sft")

# STRICT 3-TARGET ANTI-CONTAMINATION FILTER
BANNED_SUBSTRINGS = ("sudoku", "wordle", "frozenlake", "frozen lake")


def contains_banned(text: str) -> bool:
    tl = text.lower()
    for kw in BANNED_SUBSTRINGS:
        if kw in tl:
            return True
    return False


def write_shard(path: str, arr: np.ndarray):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        arr.astype(np.uint16).tofile(f)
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
    tok = MiniAgentTokenizer()
    eot = tok.eot_id

    out_dir = os.path.join(SHARDS_DIR, domain)
    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("total_train_tokens", 0) >= target_tokens * 0.98:
            print(f"[{domain}] Already complete ({meta['total_train_tokens']/1e6:.1f}M tok). Skipping.", flush=True)
            return meta

    t0 = time.time()
    val_done = (val_tokens == 0)
    val_buf = np.empty(val_tokens, dtype=np.uint16) if val_tokens > 0 else None
    val_pos = 0

    shard_buf = np.empty(SHARD_SIZE, dtype=np.uint16)
    shard_pos = 0
    shard_idx = 0
    train_written = 0
    docs_seen = 0
    docs_filtered = 0
    last_log = t0
    batch = []

    def flush_batch(texts):
        nonlocal val_done, val_pos, shard_pos, shard_idx, train_written, docs_seen, last_log
        encoded = tok.encode_batch(texts)
        docs_seen += len(texts)
        total_len = sum(len(x) + 1 for x in encoded)
        flat = np.empty(total_len, dtype=np.uint16)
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
        if now - last_log >= 30.0:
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
        if contains_banned(text):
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
        "docs_filtered_targets": int(docs_filtered),
        "banned_keywords": list(BANNED_SUBSTRINGS),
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
# 3-Pillar Synthetic General Agent Pre-training Shards
# ============================================================

def _gen_synthetic_general_shard(args):
    shard_idx, target_tokens, base_seed = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    load_wordlists()
    tok = MiniAgentTokenizer()
    eot = tok.eot_id
    rng = random.Random(base_seed + shard_idx * 1_000_003)

    fams = list(DEFAULT_ENV_WEIGHTS.keys())
    probs = [DEFAULT_ENV_WEIGHTS[f] for f in fams]

    buf = np.empty(target_tokens, dtype=np.uint16)
    pos = 0
    docs = 0
    while pos < target_tokens:
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = generate_expert_trajectory(fam, seed=seed, include_error_recovery=(rng.random() < 0.14))
        text = tok.format_chat(msgs, tools=tools, add_generation_prompt=False)
        ids = tok.encode(text)
        n = min(len(ids), target_tokens - pos)
        buf[pos : pos + n] = ids[:n]
        pos += n
        if pos < target_tokens:
            buf[pos] = eot
            pos += 1
        docs += 1

    out_dir = os.path.join(SHARDS_DIR, "synthetic_general")
    os.makedirs(out_dir, exist_ok=True)
    if shard_idx < 0:
        write_shard(os.path.join(out_dir, "val.bin"), buf)
    else:
        write_shard(os.path.join(out_dir, f"train_{shard_idx:04d}.bin"), buf)
    return shard_idx, pos, docs


def build_synthetic_general_shards(n_train_shards: int = 20, val_tokens: int = 10_000_000):
    out_dir = os.path.join(SHARDS_DIR, "synthetic_general")
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("num_train_shards", 0) >= n_train_shards:
            print(f"[synthetic_general] Already complete ({meta['total_train_tokens']/1e6:.1f}M tok). Skipping.", flush=True)
            return meta

    t0 = time.time()
    jobs = [(-1, val_tokens, 910000)] + [(i, SHARD_SIZE, 110000) for i in range(n_train_shards)]
    workers = min(len(jobs), max(1, (os.cpu_count() or 16) // 2))
    print(f"[synthetic_general] Generating {n_train_shards}x100M train + {val_tokens/1e6:.0f}M val across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_gen_synthetic_general_shard, jobs))
    total_train = sum(pos for idx, pos, _ in res if idx >= 0)
    total_docs = sum(docs for _, _, docs in res)
    meta = {
        "domain": "synthetic_general",
        "num_train_shards": n_train_shards,
        "total_train_tokens": int(total_train),
        "val_tokens": int(val_tokens),
        "docs_seen": int(total_docs),
        "env_weights": DEFAULT_ENV_WEIGHTS,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[synthetic_general] DONE! {total_train/1e6:.1f}M tok ({total_docs:,} episodes) in {time.time()-t0:.1f}s", flush=True)
    return meta


# ============================================================
# Stage 3 Unified-Format Assistant-Masked Multi-Domain SFT
# ============================================================

def _gen_sft_chunk(args):
    chunk_id, n_episodes, base_seed, seq_len = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    load_wordlists()
    tok = MiniAgentTokenizer()
    rng = random.Random(base_seed + chunk_id * 99991)

    fams = list(DEFAULT_ENV_WEIGHTS.keys())
    probs = [DEFAULT_ENV_WEIGHTS[f] for f in fams]
    eot = tok.eot_id

    seqs_x, seqs_y = [], []
    cur_x: List[int] = []
    cur_y: List[int] = []

    for _ in range(n_episodes):
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = generate_expert_trajectory(fam, seed=seed, include_error_recovery=(rng.random() < 0.20))

        # Use the EXACT unified encode_sft_example() so SFT matches format_chat() 100%!
        ep_ids, ep_mask = tok.encode_sft_example(msgs, tools=tools, max_len=seq_len)
        ep_ids.append(eot)
        ep_mask.append(0)
        if len(ep_ids) > seq_len + 1:
            ep_ids = ep_ids[: seq_len + 1]
            ep_mask = ep_mask[: seq_len + 1]

        x_part = ep_ids[:-1]
        y_part = [tid if m == 1 else -100 for tid, m in zip(ep_ids[1:], ep_mask[1:])]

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


def build_sft_dataset(n_train_episodes: int = 180_000, n_val_episodes: int = 3_000, seq_len: int = 2048, sft_dir: str = SFT_DIR):
    os.makedirs(sft_dir, exist_ok=True)
    if os.path.exists(os.path.join(sft_dir, "train_x.npy")) and os.path.exists(os.path.join(sft_dir, "val_x.npy")):
        print(f"[SFT] Dataset already exists in {sft_dir}. Skipping.", flush=True)
        return

    t0 = time.time()
    workers = min(32, max(1, (os.cpu_count() or 16) // 2))
    per_w = n_train_episodes // workers
    train_jobs = [(i, per_w, 610000, seq_len) for i in range(workers)]
    print(f"[SFT] Generating {n_train_episodes:,} unified-format non-target SFT episodes into {sft_dir} across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_gen_sft_chunk, train_jobs))
    train_x = np.concatenate([p[0] for p in parts], axis=0)
    train_y = np.concatenate([p[1] for p in parts], axis=0)

    # Disjoint validation split
    val_x, val_y = _gen_sft_chunk((0, n_val_episodes, 8_200_000, seq_len))

    np.save(os.path.join(sft_dir, "train_x.npy"), train_x)
    np.save(os.path.join(sft_dir, "train_y.npy"), train_y)
    np.save(os.path.join(sft_dir, "val_x.npy"), val_x)
    np.save(os.path.join(sft_dir, "val_y.npy"), val_y)
    meta = {
        "train_seqs": int(len(train_x)),
        "val_seqs": int(len(val_x)),
        "seq_len": seq_len,
        "train_tokens_M": round(train_x.size / 1e6, 2),
        "supervised_ratio": round(float((train_y != -100).mean()), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(sft_dir, "meta.json"), "w") as f:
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="all", choices=["all", "web", "synth", "sft"])
    parser.add_argument("--sft_episodes", type=int, default=180_000)
    parser.add_argument("--sft_dir", type=str, default=SFT_DIR)
    parser.add_argument("--synth_shards", type=int, default=20)
    args = parser.parse_args()

    # Pre-build tokenizer and strict train/eval English wordlists once
    MiniAgentTokenizer()
    load_wordlists()

    if args.only in ("all", "synth"):
        build_synthetic_general_shards(n_train_shards=args.synth_shards, val_tokens=10_000_000)

    if args.only in ("all", "sft"):
        build_sft_dataset(n_train_episodes=args.sft_episodes, n_val_episodes=3_000, seq_len=2048, sft_dir=args.sft_dir)

    if args.only in ("all", "web"):
        specs = [
            ("fineweb_edu", 5_000_000_000, 20_000_000),
            ("cosmopedia",  1_600_000_000, 10_000_000),
            ("finemath",    1_400_000_000, 10_000_000),
            ("code",        1_000_000_000,  5_000_000),
        ]
        print(f"[web] Starting strict 3-target-filtered tokenization for {[s[0] for s in specs]}...", flush=True)
        with ProcessPoolExecutor(max_workers=len(specs)) as ex:
            results = list(ex.map(run_web_domain, specs))
        print("\n=== WEB SHARDS COMPLETE ===", flush=True)
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
