# MiniAgent-218M (TorchTPU)

From-scratch **218M-parameter agentic Transformer** trained end-to-end on a single **Cloud TPU v6e-1** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base Pre-training → Mid-training & 2048 Context Extension → Agentic SFT → Pure On-Policy Standard-Benchmark DAPO/Dr.GRPO RL**) in **< 20 hours** (`19.23h` total including comprehensive 5-stage evaluation).

![Training and Evaluation Summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-218M`)
- **24 layers**, `d_model=768`, `d_ff=2048` (SwiGLU), **GQA** (`12` Q heads / `4` KV heads, `d_head=64`), RMSNorm + QK-Norm, RoPE (`theta=50000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`).
- **218.14M total parameters** (`167.81M` non-embedding).
- **Optimizers:** Hybrid **Muon** (Newton-Schulz orthogonalized updates on 2D hidden weights) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO.

## TorchTPU Performance & HBM Saturation (`v6e-1`, `31.24 GiB` HBM)
- **Stage 1 Base Pre-training (`T=1024, B=20, CH=10, GA=14`):** `151–154k tok/s` (`25.3% MFU`), **`27.07 GiB (86.7% HBM)`**, **`98.8%` duty cycle**, `0` XLA recompilations (`4.08B` tokens in `7.50h`).
- **Stage 2 Mid-training & WSD Decay (`T=2048, B=10, CH=10, GA=14`):** `140.8k tok/s` (`26.3% MFU`), **`27.09 GiB (86.7% HBM)`**, **`98.5%` duty cycle** (`5.17B` cumulative tokens in `2.18h`).
- **Stage 3 Agentic SFT (`T=2048, B=10, CH=10, GA=8`):** `139.8k tok/s`, **`27.16 GiB (86.9% HBM)`** (`2.0` epochs on `sft_v2` in `1.00h`).
- **Stage 4 Pure On-Policy RL (`rollout_B=128 = 16×8`, `train_B=16, T=1536`):** On-TPU causal prefill mask construction, dual static decode buckets (`B=128` + `B=32`), 8-subprocess auto-recycling `ALFWorldWorkerPool` (15× faster ALFWorld resets/steps), and `1.7s` full GRPO backward+AdamW updates.

## Standard Open-Source RL Benchmark Results

| Benchmark (Strictly Held-Out Official Split) | `stage2_midtrain` | `stage3_sft` | `stage4_grpo_s25` | `stage4_grpo_s50` |
| :--- | :---: | :---: | :---: | :---: |
| **FineWeb-Edu / Code Val PPL** ↓ | **20.03 / 2.32** | 25.56 / 2.45 | 25.67 / 2.46 | 25.70 / 2.46 |
| **PIQA / HellaSwag / ARC-C / MMLU (`n=400`)** | 65.5 / **42.0** / 25.2 / **27.8%** | 66.8 / 38.5 / 25.5 / 24.2% | 66.8 / 39.0 / **25.8** / 24.8% | **67.0** / 38.8 / 25.0 / 24.8% |
| **ALFWorld `valid_seen` (`n=50`, 25 turns)** | 0.0% | 26.0% | 38.0% | **44.0% (+18.0)** |
| **ALFWorld `valid_unseen` (`n=50`, 25 turns)** | 0.0% | 12.0% | **22.0% (+10.0)** | 20.0% |
| **BFCL v4 Single-Turn (`n=300`, 0-shot)** | 27.0% (`49%` simple) | **29.7%** (`54%` simple) | 28.0% (`52%` simple) | 23.7% (`20%` parallel) |
| **Countdown-3to4 (`test[25000:25200]`, `n=200`)** | 0.0% | **9.5%** | 8.0% | **9.5%** |
| **Reasoning-Gym (`seed=200000`, `n=160`)** | 1.9% | **13.1%** (`42.5%` K&K) | 12.5% (`7.5%` arith/sum) | 8.1% |
| **MBPP Python Sandbox (`test[:100]`, `<=3` turns)** | 1.0% | **8.0%** | 6.0% | **8.0%** |
| **GSM8K CoT (`test[:200]`)** | 4.5% | 7.5% | 7.5% | **8.0%** |
| **Agentic Benchmark Macro Avg (5 suites)** | 0.6% | 9.9% | 11.3% | **11.5%** |

## Repository Structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` — `MiniAgent-218M` architecture, RoPE/GQA/QK-Norm, chunked CE loss, SmolLM2 chat/tool formatting.
- `prepare_pretrain_data.py`, `prepare_sft_data.py`, `prepare_v2_benchmark_sft.py`, `augment_sft_with_envs.py` — Streaming pre-training tokenization and SFT packing pipelines.
- `train_pretrain.py` — Stage 1 Base Pre-training & Stage 2 Mid-training with Muon+AdamW, WSD schedule, and TPU telemetry/W&B logging.
- `train_sft.py` — Stage 3 Assistant-masked Agentic SFT.
- `benchmark_envs.py`, `benchmark_rollout.py`, `generation.py`, `train_grpo.py` — Standard open-source RL environments (ALFWorld, BFCL v4 Multi-Turn & Single-Turn, MBPP Sandbox, Countdown-3to4, Reasoning-Gym), dual-bucket static KV-cache TPU generator, and Verified-Only Dr.GRPO + DAPO RL trainer.
- `eval_suite.py` — Multi-stage evaluation across Val PPL, zero-shot MC benchmarks, GSM8K, BFCL v4 Single-Turn & Multi-Turn, ALFWorld seen/unseen, MBPP, Countdown-3to4, and Reasoning-Gym.
- `tools_env.py`, `rl_envs.py` — Calculator/tool execution helpers and legacy stateful environment definitions.
