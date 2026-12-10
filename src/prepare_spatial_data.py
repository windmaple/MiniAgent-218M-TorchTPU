#!/usr/bin/env python3
"""Parallel data preparation for MiniAgent-218M (Zero-FrozenLake Spatial/MDP Transfer).

Outputs under ~/data/frozenlake_218m/:
  - shards/synthetic_spatial/train_*.bin + val.bin (2.0B tokens across 7 non-FrozenLake envs)
  - sft/{train_x,train_y,val_x,val_y}.npy (packed 2048-token assistant-masked SFT, unified <tools>)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import time
from typing import List

import numpy as np

from spatial_envs import generate_spatial_trajectory
from tokenizer_utils import MiniAgentTokenizer

SHARD_SIZE = 100_000_000
BASE_DIR = os.path.expanduser("~/data/frozenlake_218m")
SHARDS_DIR = os.path.join(BASE_DIR, "shards")
SFT_DIR = os.path.join(BASE_DIR, "sft")

ENV_WEIGHTS = {
    "grid_nav_det": 0.25,
    "corridor_detour": 0.20,
    "stochastic_drift_mdp": 0.20,
    "windy_corridor_hard": 0.14,
    "grid_map_lookup": 0.09,
    "key_door_maze": 0.06,
    "portal_grid_nav": 0.06,
}


def write_shard(path: str, arr: np.ndarray):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        arr.astype(np.uint16).tofile(f)
    os.replace(tmp, path)


def _gen_spatial_shard(args):
    shard_idx, target_tokens, base_seed, out_dir = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = MiniAgentTokenizer()
    eot = tok.eot_id
    rng = random.Random(base_seed + shard_idx * 1_000_003)

    fams = list(ENV_WEIGHTS.keys())
    probs = [ENV_WEIGHTS[f] for f in fams]

    buf = np.empty(target_tokens, dtype=np.uint16)
    pos = 0
    docs = 0
    while pos < target_tokens:
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = generate_spatial_trajectory(fam, seed, include_error_recovery=(rng.random() < 0.12))
        text = tok.format_chat(msgs, tools=tools, add_generation_prompt=False)
        ids = tok.encode(text)
        n = min(len(ids), target_tokens - pos)
        buf[pos : pos + n] = ids[:n]
        pos += n
        if pos < target_tokens:
            buf[pos] = eot
            pos += 1
        docs += 1

    os.makedirs(out_dir, exist_ok=True)
    if shard_idx < 0:
        write_shard(os.path.join(out_dir, "val.bin"), buf)
    else:
        write_shard(os.path.join(out_dir, f"train_{shard_idx:04d}.bin"), buf)
    return shard_idx, pos, docs


def build_synthetic_spatial_shards(
    n_train_shards: int = 160,
    shard_tokens: int = 12_500_000,
    val_tokens: int = 10_000_000,
):
    out_dir = os.path.join(SHARDS_DIR, "synthetic_spatial")
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta.get("total_train_tokens", 0) >= n_train_shards * shard_tokens:
            print(f"[synthetic_spatial] Already complete ({meta['total_train_tokens']/1e6:.1f}M tok). Skipping.", flush=True)
            return meta

    t0 = time.time()
    jobs = []
    val_path = os.path.join(out_dir, "val.bin")
    if not (os.path.exists(val_path) and os.path.getsize(val_path) == val_tokens * 2):
        jobs.append((-1, val_tokens, 900000, out_dir))
    for i in range(n_train_shards):
        p = os.path.join(out_dir, f"train_{i:04d}.bin")
        if not (os.path.exists(p) and os.path.getsize(p) == shard_tokens * 2):
            jobs.append((i, shard_tokens, 100000, out_dir))
    workers = min(len(jobs), max(1, int((os.cpu_count() or 16) * 0.80)))
    print(
        f"[synthetic_spatial] Generating {len(jobs)} shards ({n_train_shards}x{shard_tokens/1e6:.1f}M train + {val_tokens/1e6:.0f}M val) across {workers} workers...",
        flush=True,
    )
    res = []
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_gen_spatial_shard, jobs))
    total_train = n_train_shards * shard_tokens
    total_docs = sum(docs for _, _, docs in res)
    meta = {
        "domain": "synthetic_spatial",
        "num_train_shards": n_train_shards,
        "shard_tokens": int(shard_tokens),
        "total_train_tokens": int(total_train),
        "val_tokens": int(val_tokens),
        "docs_seen": int(total_docs),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[synthetic_spatial] DONE! {total_train/1e6:.1f}M train tok ({total_docs:,} episodes) in {time.time()-t0:.1f}s", flush=True)
    return meta


def _gen_sft_chunk(args):
    chunk_id, n_episodes, base_seed, seq_len = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    tok = MiniAgentTokenizer()
    rng = random.Random(base_seed + chunk_id * 99991)

    fams = list(ENV_WEIGHTS.keys())
    probs = [ENV_WEIGHTS[f] for f in fams]
    eot = tok.eot_id

    seqs_x, seqs_y = [], []
    cur_x: List[int] = []
    cur_y: List[int] = []

    for _ in range(n_episodes):
        fam = rng.choices(fams, weights=probs, k=1)[0]
        seed = rng.randint(1, 2_000_000_000)
        msgs, tools = generate_spatial_trajectory(fam, seed, include_error_recovery=(rng.random() < 0.18))

        ep_ids: List[int] = []
        ep_mask: List[bool] = []
        sys_added = False
        for m in msgs:
            role = m["role"]
            content = m["content"]
            if role == "system" and tools and not sys_added:
                sys_added = True
                content = tok.format_system_prompt(tools=tools, custom_system=content)
            h_ids = tok.encode(f"<|im_start|>{role}\n")
            b_ids = tok.encode(content)
            t_ids = tok.encode("<|im_end|>\n")
            ep_ids.extend(h_ids); ep_mask.extend([False] * len(h_ids))
            ep_ids.extend(b_ids); ep_mask.extend([role == "assistant"] * len(b_ids))
            ep_ids.extend(t_ids); ep_mask.extend([role == "assistant"] * len(t_ids))

        ep_ids.append(eot); ep_mask.append(False)

        # Keep head (initial map) + tail if an episode ever exceeds seq_len+1
        if len(ep_ids) > seq_len + 1:
            keep_head = min(420, seq_len // 3)
            keep_tail = (seq_len + 1) - keep_head
            ep_ids = ep_ids[:keep_head] + ep_ids[-keep_tail:]
            ep_mask = ep_mask[:keep_head] + ep_mask[-keep_tail:]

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


def build_sft_dataset(n_train_episodes: int = 120_000, n_val_episodes: int = 2_500, seq_len: int = 2048):
    os.makedirs(SFT_DIR, exist_ok=True)
    if os.path.exists(os.path.join(SFT_DIR, "train_x.npy")) and os.path.exists(os.path.join(SFT_DIR, "val_x.npy")):
        print("[SFT] Dataset already exists. Skipping.", flush=True)
        return

    t0 = time.time()
    workers = min(128, max(1, int((os.cpu_count() or 16) * 0.75)))
    per_w = n_train_episodes // workers
    train_jobs = [(i, per_w, 500000, seq_len) for i in range(workers)]
    print(f"[SFT] Generating {n_train_episodes:,} non-FrozenLake spatial SFT episodes across {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(_gen_sft_chunk, train_jobs))
    train_x = np.concatenate([p[0] for p in parts], axis=0)
    train_y = np.concatenate([p[1] for p in parts], axis=0)
    val_workers = min(16, workers)
    val_per = max(1, n_val_episodes // val_workers)
    val_jobs = [(i, val_per, 8_000_000, seq_len) for i in range(val_workers)]
    with ProcessPoolExecutor(max_workers=val_workers) as ex:
        val_parts = list(ex.map(_gen_sft_chunk, val_jobs))
    val_x = np.concatenate([p[0] for p in val_parts], axis=0)
    val_y = np.concatenate([p[1] for p in val_parts], axis=0)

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


def main():
    global BASE_DIR, SHARDS_DIR, SFT_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=str, default="all", choices=["all", "spatial", "sft"])
    parser.add_argument("--base_dir", type=str, default=BASE_DIR)
    parser.add_argument("--n_shards", type=int, default=160)
    parser.add_argument("--shard_tokens", type=int, default=12_500_000)
    parser.add_argument("--n_sft_episodes", type=int, default=120_000)
    args = parser.parse_args()

    BASE_DIR = os.path.expanduser(args.base_dir)
    SHARDS_DIR = os.path.join(BASE_DIR, "shards")
    SFT_DIR = os.path.join(BASE_DIR, "sft")

    MiniAgentTokenizer()
    if args.only in ("all", "spatial"):
        build_synthetic_spatial_shards(
            n_train_shards=args.n_shards,
            shard_tokens=args.shard_tokens,
            val_tokens=10_000_000,
        )
    if args.only in ("all", "sft"):
        build_sft_dataset(n_train_episodes=args.n_sft_episodes, n_val_episodes=2_500, seq_len=2048)


if __name__ == "__main__":
    main()
