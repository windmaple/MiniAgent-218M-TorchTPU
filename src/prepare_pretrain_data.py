import os
import sys
import time
import json
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset
from tokenizer_utils import MiniAgentTokenizer

SHARD_SIZE = 100_000_000  # 100M tokens per shard (200 MB uint16)
BASE_DIR = os.path.expanduser("~/data/miniagent/data/shards")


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
    os.environ["RAYON_NUM_THREADS"] = "10"
    tok = MiniAgentTokenizer()
    eot = tok.eot_id

    out_dir = os.path.join(BASE_DIR, domain)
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
    val_buf = np.empty(val_tokens, dtype=np.uint16) if val_tokens > 0 else None
    val_pos = 0

    shard_buf = np.empty(SHARD_SIZE, dtype=np.uint16)
    shard_pos = 0
    shard_idx = 0
    train_written = 0
    docs_seen = 0
    last_log = t0

    batch = []

    def flush_batch(texts):
        nonlocal val_done, val_pos, shard_pos, shard_idx, train_written, docs_seen, last_log
        encoded = tok.encode_batch(texts)
        docs_seen += len(texts)
        # Flatten into one numpy array with EOT after each doc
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
        # First fill validation buffer if needed
        if not val_done:
            need = val_tokens - val_pos
            take = min(need, len(flat) - cursor)
            val_buf[val_pos : val_pos + take] = flat[cursor : cursor + take]
            val_pos += take
            cursor += take
            if val_pos >= val_tokens:
                val_path = os.path.join(out_dir, "val.bin")
                write_shard(val_path, val_buf)
                val_done = True
                print(f"[{domain}] Wrote val.bin ({val_tokens/1e6:.1f}M tokens) in {time.time()-t0:.1f}s", flush=True)

        # Fill train shards
        while cursor < len(flat) and train_written < target_tokens:
            rem_target = target_tokens - train_written
            rem_shard = SHARD_SIZE - shard_pos
            take = min(len(flat) - cursor, rem_shard, rem_target)
            shard_buf[shard_pos : shard_pos + take] = flat[cursor : cursor + take]
            shard_pos += take
            cursor += take
            train_written += take

            if shard_pos == SHARD_SIZE:
                spath = os.path.join(out_dir, f"train_{shard_idx:04d}.bin")
                write_shard(spath, shard_buf)
                shard_idx += 1
                shard_pos = 0

        now = time.time()
        if now - last_log >= 20.0:
            rate = (train_written + (val_pos if val_tokens else 0)) / max(1e-3, now - t0) / 1e6
            print(
                f"[{domain}] train={train_written/1e6:7.1f}M / {target_tokens/1e6:.0f}M "
                f"| shards={shard_idx} | docs={docs_seen:,} | {rate:.2f}M tok/s",
                flush=True,
            )
            last_log = now

    for text in text_iter:
        if not text or len(text) < 50:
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

    if shard_pos > 1_000_000:  # save trailing partial shard if >= 1M tokens
        spath = os.path.join(out_dir, f"train_{shard_idx:04d}.bin")
        write_shard(spath, shard_buf[:shard_pos])
        shard_idx += 1

    elapsed = time.time() - t0
    meta = {
        "domain": domain,
        "num_train_shards": shard_idx,
        "total_train_tokens": int(train_written),
        "val_tokens": int(val_pos if val_done else 0),
        "docs_seen": int(docs_seen),
        "elapsed_sec": round(elapsed, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{domain}] DONE! {train_written/1e6:.1f}M train tokens ({shard_idx} shards) in {elapsed:.1f}s", flush=True)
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
    # High-signal code + code instructions + structured JSON/Python/Markdown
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

    try:
        ds_cb = load_dataset("rombodawg/code_bagel", split="train", streaming=True)
        for row in ds_cb:
            ins = (row.get("instruction") or "").strip()
            inp = (row.get("input") or "").strip()
            out = (row.get("output") or "").strip()
            if ins and out:
                yield f"Instruction:\n{ins}\n{inp}\n\nAnswer:\n{out}"
    except Exception as e:
        print(f"[code] code_bagel note: {e}", flush=True)


def run_domain(spec):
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
    parser.add_argument("--domains", nargs="+", default=["fineweb_edu", "cosmopedia", "finemath", "code"])
    args = parser.parse_args()

    # Pre-download tokenizer once before forking
    MiniAgentTokenizer()

    specs = {
        "fineweb_edu": ("fineweb_edu", 3_400_000_000, 20_000_000),
        "cosmopedia":  ("cosmopedia",  1_500_000_000, 10_000_000),
        "finemath":    ("finemath",      800_000_000, 10_000_000),
        "code":        ("code",          450_000_000,  5_000_000),
    }
    selected = [specs[d] for d in args.domains]
    print(f"Starting parallel tokenization for domains: {[s[0] for s in selected]}", flush=True)
    with ProcessPoolExecutor(max_workers=len(selected)) as ex:
        results = list(ex.map(run_domain, selected))
    print("\n=== ALL PRETRAIN SHARDS COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
