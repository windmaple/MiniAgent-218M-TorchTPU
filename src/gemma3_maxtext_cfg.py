"""Shared MaxText Gemma 3 270M configuration builder and TPU telemetry helpers."""
import os
import re
import subprocess
from typing import Dict, List, Optional

import maxtext
from maxtext.configs import pyconfig

# Exact Gemma 3 270M architecture constants (268,098,176 total / 100,326,016 non-embedding params)
GEMMA3_270M_ARCH = {
    "model_name": "gemma3-4b",  # Uses Gemma3DecoderLayer with head_dim**-0.5 query scaling
    "override_model_config": "true",
    "base_num_decoder_layers": "18",
    "base_emb_dim": "640",
    "base_num_query_heads": "4",
    "base_num_kv_heads": "1",
    "base_mlp_dim": "2048",
    "head_dim": "256",
    "sliding_window_size": "512",
    "local_rope_max_timescale": "10000",
    "rope_max_timescale": "1000000",
    "rope_linear_scaling_factor": "1.0",
    "vocab_size": "262144",
    "logits_via_embedding": "true",
    "normalize_embedding_logits": "true",
    "use_post_attn_norm": "true",
    "use_post_ffw_norm": "true",
    "normalization_layer_epsilon": "1e-6",
    "use_multimodal": "false",
    "scan_layers": "true",
}

GEMMA3_270M_TOTAL_PARAMS = 268_098_176
GEMMA3_270M_NON_EMB_PARAMS = 100_326_016


def get_maxtext_base_yml() -> str:
    return os.path.join(os.path.dirname(maxtext.__file__), "configs", "base.yml")


def build_maxtext_gemma3_270m_config(extra_overrides: Optional[List[str]] = None):
    """Initialize a MaxText HyperParameters config for randomly-initialized Gemma 3 270M."""
    argv = ["train_maxtext.py", get_maxtext_base_yml()]
    for k, v in GEMMA3_270M_ARCH.items():
        argv.append(f"{k}={v}")
    if extra_overrides:
        argv.extend(extra_overrides)
    return pyconfig.initialize(argv)


def estimate_flops_per_token(seq_len: int) -> float:
    """Exact FLOPs/token for Gemma 3 270M hybrid 5:1 sliding/global attention + 262k LM head."""
    n_layers = 18
    n_slide = 15
    n_full = 3
    attn_dim = 4 * 256  # n_heads * head_dim
    slide_ctx = min(seq_len, 512)
    return float(
        6 * GEMMA3_270M_TOTAL_PARAMS
        + 12 * attn_dim * (n_full * seq_len + n_slide * slide_ctx)
    )


def get_peak_bf16_flops(num_devices: int) -> float:
    """TPU v5e BF16 peak FLOPs: 197 TFLOPS per chip."""
    return 197e12 * num_devices


def query_tpu_telemetry() -> Dict[str, float]:
    """Query TPU HBM usage and duty cycle via `tpu-info` CLI (non-fatal on error)."""
    try:
        out = subprocess.check_output(
            ["tpu-info", "--metric", "hbm_usage", "--metric", "duty_cycle_percent"],
            stderr=subprocess.DEVNULL,
            timeout=10,
            text=True,
        )
        hbms = re.findall(r"([0-9.]+)\s*GiB\s*/\s*([0-9.]+)\s*GiB", out)
        duties = re.findall(r"([0-9.]+)%", out)
        res: Dict[str, float] = {}
        if hbms:
            used = [float(u) for u, _ in hbms]
            tot = [float(t) for _, t in hbms]
            mean_u = sum(used) / len(used)
            mean_t = sum(tot) / len(tot)
            res["tpu/hbm_used_gib"] = round(mean_u, 2)
            res["tpu/hbm_total_gib"] = round(mean_t, 2)
            res["tpu/hbm_util_pct"] = round(mean_u / max(1e-6, mean_t) * 100.0, 1)
        if duties:
            vals = [float(d) for d in duties]
            res["tpu/duty_cycle_pct"] = round(sum(vals) / len(vals), 1)
        return res
    except Exception:
        return {}
