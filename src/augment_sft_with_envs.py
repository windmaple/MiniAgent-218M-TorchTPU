import json
import os
import random
import time

import numpy as np

from prepare_sft_data import pack_sft_examples
from rl_envs import ENV_REGISTRY, make_env
from tokenizer_utils import MiniAgentTokenizer

SFT_DIR = os.path.expanduser("~/data/miniagent/data/sft")
EVAL_DIR = os.path.expanduser("~/data/miniagent/data/eval")


def main():
    t0 = time.time()
    tok = MiniAgentTokenizer()

    # 1. Generate 15,000 verified stateful multi-turn trajectories (TRAIN seeds 0..19999)
    env_names = list(ENV_REGISTRY.keys())
    train_env_examples = []
    val_env_examples = []
    for ei, ename in enumerate(env_names):
        env = make_env(ename)
        base_seed = ei * 4000
        for s in range(3000):
            train_env_examples.append(env.gold_trajectory(seed=base_seed + s))
        for s in range(60):
            val_env_examples.append(env.gold_trajectory(seed=base_seed + 3500 + s))
        print(f"Generated 3,000 train + 60 val trajectories for env '{ename}'", flush=True)

    rng = random.Random(2026)
    rng.shuffle(train_env_examples)
    rng.shuffle(val_env_examples)

    x_env_tr, y_env_tr = pack_sft_examples(tok, train_env_examples, seq_len=2048)
    x_env_va, y_env_va = pack_sft_examples(tok, val_env_examples, seq_len=2048)

    # Concatenate with existing SFT packed dataset (backup original marker so idempotent!)
    marker = os.path.join(SFT_DIR, "env_augmented.done")
    if os.path.exists(marker):
        print("SFT dataset already augmented with RL environments. Skipping concat.", flush=True)
    else:
        orig_x_tr = np.load(os.path.join(SFT_DIR, "train_x.npy"))
        orig_y_tr = np.load(os.path.join(SFT_DIR, "train_y.npy"))
        orig_x_va = np.load(os.path.join(SFT_DIR, "val_x.npy"))
        orig_y_va = np.load(os.path.join(SFT_DIR, "val_y.npy"))

        # Upweight stateful env trajectories 2x so SFT gives a rock-solid prior for RL!
        comb_x_tr = np.concatenate([orig_x_tr, x_env_tr, x_env_tr], axis=0)
        comb_y_tr = np.concatenate([orig_y_tr, y_env_tr, y_env_tr], axis=0)
        perm = np.random.default_rng(42).permutation(len(comb_x_tr))
        comb_x_tr = comb_x_tr[perm]
        comb_y_tr = comb_y_tr[perm]

        comb_x_va = np.concatenate([orig_x_va, x_env_va], axis=0)
        comb_y_va = np.concatenate([orig_y_va, y_env_va], axis=0)

        np.save(os.path.join(SFT_DIR, "train_x.npy"), comb_x_tr)
        np.save(os.path.join(SFT_DIR, "train_y.npy"), comb_y_tr)
        np.save(os.path.join(SFT_DIR, "val_x.npy"), comb_x_va)
        np.save(os.path.join(SFT_DIR, "val_y.npy"), comb_y_va)
        with open(marker, "w") as f:
            json.dump({
                "orig_train_seqs": int(len(orig_x_tr)),
                "env_train_seqs_added": int(len(x_env_tr) * 2),
                "total_train_seqs": int(len(comb_x_tr)),
                "total_val_seqs": int(len(comb_x_va)),
                "elapsed_sec": round(time.time() - t0, 1),
            }, f, indent=2)
        print(f"Augmented SFT: {len(orig_x_tr):,} -> {len(comb_x_tr):,} packed seqs (2048 tok)!", flush=True)

    # 2. Save strictly held-out Stateful RL Environment Eval Spec (100 episodes: 20 per env, seeds 200000+)
    eval_env_path = os.path.join(EVAL_DIR, "eval_rl_envs.jsonl")
    with open(eval_env_path, "w") as f:
        for ei, ename in enumerate(env_names):
            for k in range(20):
                f.write(json.dumps({"env_name": ename, "seed": 200000 + ei * 1000 + k}) + "\n")
    print(f"Saved 100 held-out stateful RL env eval specs -> {eval_env_path}", flush=True)


if __name__ == "__main__":
    main()
