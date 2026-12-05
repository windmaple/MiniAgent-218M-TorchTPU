#!/usr/bin/env python3
"""Multi-chip TorchTPU launcher wrapper.

Calls `torch.tpu.distributed.set_tpu_launch_env()` in the parent process before
launching `torchrun` across all attached TPU chips (e.g. 8 chips on v5litepod-8).

Usage:
    python src/launch_tpu.py src/train_pretrain.py --stage stage1_base ...
    python src/launch_tpu.py --nproc 8 src/train_sft.py --init_from ...
"""
import argparse
import os
import subprocess
import sys

import torch
import torch_tpu


def main() -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--nproc", type=int, default=0, help="Number of TPU chips (0 = auto-detect all)")
    parser.add_argument("--master_port", type=int, default=29500)
    known, rest = parser.parse_known_args()

    if not rest or rest[0] in ("-h", "--help"):
        print(__doc__)
        return 0

    nproc = known.nproc if known.nproc > 0 else torch.accelerator.device_count()
    if nproc <= 1:
        return subprocess.call([sys.executable, *rest])

    torch.tpu.distributed.set_tpu_launch_env(nproc_per_node=nproc)
    env = os.environ.copy()
    cpu_cnt = os.cpu_count() or 8
    env.setdefault("OMP_NUM_THREADS", str(max(1, min(8, cpu_cnt // (nproc * 2)))))

    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        f"--master_port={known.master_port}",
        *rest,
    ]
    print(f"[launch_tpu] Launching {nproc}-chip TorchTPU job: {' '.join(cmd)}", flush=True)
    return subprocess.call(cmd, env=env)


if __name__ == "__main__":
    sys.exit(main())
