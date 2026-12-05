import os
import re
import subprocess
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
import torch.nn as nn
import torch_tpu


def coalesced_all_reduce_grads(
    params: List[nn.Parameter],
    world_size: int,
    average: bool = True,
    use_bf16: bool = True,
) -> None:
    """Single fused in-graph all_reduce across all parameter grads (zero graph breaks)."""
    if world_size <= 1:
        return
    ranks = list(range(world_size))
    if use_bf16:
        flat = torch.cat([p.grad.bfloat16().view(-1) for p in params])
    else:
        flat = torch.cat([p.grad.float().view(-1) for p in params])
    flat = funcol.all_reduce(flat, "sum", ranks)
    if average:
        flat = flat * (1.0 / float(world_size))
    off = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[off : off + n].view_as(p).to(p.grad.dtype))
        off += n


def init_tpu_distributed() -> Tuple[int, int, int, torch.device]:
    """Initialize TorchTPU distributed process group when launched with torchrun."""
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="tpu")

    device = torch.device("tpu")
    return rank, world_size, local_rank, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def broadcast_model(model: nn.Module, world_size: int) -> None:
    """Broadcast parameters and buffers from rank 0 so all TPU replicas start identically."""
    if world_size <= 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        for b in model.buffers():
            dist.broadcast(b.data, src=0)
    torch.accelerator.synchronize()


def get_peak_bf16_flops(world_size: int = 1) -> float:
    """Return aggregate peak BF16 FLOP/s across all active TPU chips."""
    try:
        props = torch.tpu.get_device_properties(0)
        per_chip = float(props.bf16_flops_per_chip)
        if per_chip > 0:
            return per_chip * world_size
    except Exception:
        pass
    # Fallback to TPU v5e (197 TFLOP/s per chip)
    return 197e12 * world_size


def query_tpu_telemetry() -> Dict[str, float]:
    """Query live TPU HBM usage (GiB / %) and duty cycle across all chips via tpu-info."""
    out: Dict[str, float] = {}
    for cmd in [
        os.path.expanduser("~/miniforge3/envs/TorchTPU/bin/tpu-info"),
        os.path.expanduser("~/.local/bin/tpu-info"),
        "tpu-info",
    ]:
        try:
            txt = subprocess.check_output([cmd], text=True, stderr=subprocess.STDOUT, timeout=5)
            matches = re.findall(r"(\d+\.\d+)\s*GiB\s*/\s*(\d+\.\d+)\s*GiB\s*\|\s*(\d+\.\d+)%", txt)
            if matches:
                useds = [float(m[0]) for m in matches]
                totals = [float(m[1]) for m in matches]
                duties = [float(m[2]) for m in matches]
                mean_used = sum(useds) / len(useds)
                mean_total = sum(totals) / len(totals)
                mean_duty = sum(duties) / len(duties)
                out["tpu/num_chips"] = float(len(matches))
                out["tpu/hbm_used_gib"] = round(mean_used, 2)
                out["tpu/hbm_total_gib"] = round(mean_total, 2)
                out["tpu/hbm_total_used_gib"] = round(sum(useds), 2)
                out["tpu/hbm_util_pct"] = round(mean_used / max(1e-6, mean_total) * 100.0, 2)
                out["tpu/duty_cycle_pct"] = round(mean_duty, 2)
                return out
        except Exception:
            continue
    return out
