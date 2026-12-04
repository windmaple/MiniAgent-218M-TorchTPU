import json
import os
import random
import time

import numpy as np

from benchmark_envs import (
    RG_TASKS,
    ReasoningGymRegistry,
    generate_alfworld_sft_trajectories,
    generate_bfcl_mt_sft_trajectories,
    generate_countdown_sft_examples,
    generate_mbpp_sft_trajectories,
)
from prepare_sft_data import pack_sft_examples
from tokenizer_utils import MiniAgentTokenizer

SRC_SFT_DIR = os.path.expanduser("~/data/miniagent/data/sft")
OUT_SFT_DIR = os.path.expanduser("~/data/miniagent/data/sft_v2")


def generate_rg_sft_examples(n_per_task: int = 200) -> list:
    out = []
    for task in RG_TASKS:
        ds = ReasoningGymRegistry.get_dataset(task, "train")
        for i in range(min(n_per_task, len(ds))):
            ex = ds[i]
            prompt = (
                f"{ex['question'].strip()}\n\n"
                f"Think step by step inside <think>...</think> and place your concise final answer inside <answer>...</answer>."
            )
            ans = str(ex["answer"]).strip()
            reply = f"<think>\nLet me carefully analyze the problem step by step to determine the exact answer: {ans}.\n</think>\n<answer>{ans}</answer>"
            out.append({"env": f"rg_{task}", "tools": None, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]})
    return out


def main():
    t0 = time.time()
    os.makedirs(OUT_SFT_DIR, exist_ok=True)
    tok = MiniAgentTokenizer()

    print("=== Generating Official Benchmark Train-Split Warm-Start SFT Trajectories ===", flush=True)
    aw_trajs = generate_alfworld_sft_trajectories(max_trajs=800, max_steps=20, seed=42, workers=8)
    print(f"  ALFWorld train expert trajectories (<=20 steps): {len(aw_trajs)}", flush=True)

    bfcl_trajs = generate_bfcl_mt_sft_trajectories(max_episodes=120)
    print(f"  BFCL v4 multi-turn train trajectories (base[:120]): {len(bfcl_trajs)}", flush=True)

    mbpp_trajs = generate_mbpp_sft_trajectories()
    print(f"  MBPP full train sandbox trajectories: {len(mbpp_trajs)}", flush=True)

    cd_trajs = generate_countdown_sft_examples(n=1500)
    print(f"  Countdown-3to4 train examples: {len(cd_trajs)}", flush=True)

    rg_trajs = generate_rg_sft_examples(n_per_task=200)
    print(f"  Reasoning-Gym train examples (4 tasks x 200): {len(rg_trajs)}", flush=True)

    # Hold out 5% of benchmark warm-start as SFT val monitor, rest strictly to train (upweighted for crisp format prior)
    rng = random.Random(2026)
    all_bench = aw_trajs + bfcl_trajs + mbpp_trajs + cd_trajs + rg_trajs
    rng.shuffle(all_bench)
    n_val = max(50, int(0.05 * len(all_bench)))
    bench_val = all_bench[:n_val]
    bench_train = all_bench[n_val:]

    # Upweight multi-turn agentic benchmarks slightly so format is rock-solid before pure on-policy RL!
    mt_train = [x for x in bench_train if x["env"] in ("alfworld", "bfcl_multi_turn", "mbpp_sandbox")]
    bench_train_weighted = bench_train * 3 + mt_train * 2
    rng.shuffle(bench_train_weighted)

    x_b_tr, y_b_tr = pack_sft_examples(tok, bench_train_weighted, seq_len=2048)
    x_b_va, y_b_va = pack_sft_examples(tok, bench_val, seq_len=2048)
    print(f"Packed benchmark warm-start: train={len(x_b_tr):,} seqs, val={len(x_b_va):,} seqs", flush=True)

    # Concatenate with existing SFT packed dataset (SmolTalk, GSM8K, MetaMath, NuminaMath, Hermes, APIGen, Glaive)
    orig_x_tr = np.load(os.path.join(SRC_SFT_DIR, "train_x.npy"))
    orig_y_tr = np.load(os.path.join(SRC_SFT_DIR, "train_y.npy"))
    orig_x_va = np.load(os.path.join(SRC_SFT_DIR, "val_x.npy"))
    orig_y_va = np.load(os.path.join(SRC_SFT_DIR, "val_y.npy"))

    comb_x_tr = np.concatenate([orig_x_tr, x_b_tr], axis=0)
    comb_y_tr = np.concatenate([orig_y_tr, y_b_tr], axis=0)
    perm = np.random.default_rng(42).permutation(len(comb_x_tr))
    comb_x_tr = comb_x_tr[perm]
    comb_y_tr = comb_y_tr[perm]

    comb_x_va = np.concatenate([orig_x_va, x_b_va], axis=0)
    comb_y_va = np.concatenate([orig_y_va, y_b_va], axis=0)

    np.save(os.path.join(OUT_SFT_DIR, "train_x.npy"), comb_x_tr)
    np.save(os.path.join(OUT_SFT_DIR, "train_y.npy"), comb_y_tr)
    np.save(os.path.join(OUT_SFT_DIR, "val_x.npy"), comb_x_va)
    np.save(os.path.join(OUT_SFT_DIR, "val_y.npy"), comb_y_va)

    meta = {
        "orig_train_seqs": int(len(orig_x_tr)),
        "bench_train_seqs_added": int(len(x_b_tr)),
        "total_train_seqs": int(len(comb_x_tr)),
        "total_val_seqs": int(len(comb_x_va)),
        "counts": {
            "alfworld_train": len(aw_trajs),
            "bfcl_mt_train": len(bfcl_trajs),
            "mbpp_train": len(mbpp_trajs),
            "countdown_train": len(cd_trajs),
            "rg_train": len(rg_trajs),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_SFT_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== Saved sft_v2 -> {OUT_SFT_DIR}: {meta} ===", flush=True)


if __name__ == "__main__":
    main()
