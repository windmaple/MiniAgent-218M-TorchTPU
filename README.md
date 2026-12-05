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

---

## Multi-Chip Scaling (`v5litepod-8`) & Zero-Sudoku CSP Transfer (`MiniAgent-24L-321M`)

Migrated the full 4-stage pipeline to **8-chip Cloud TPU `v5litepod-8`** (`8 × 16 GiB HBM`, `1,576 TFLOPS BF16` total) with:
- **Fused In-Graph Gradient `all_reduce`:** Coalesces all gradients into a single BF16 `torch.distributed._functional_collectives.all_reduce` (`17.5 ms` over ICI, zero graph breaks inside `torch.compile`).
- **8-Way Sharded Muon Newton-Schulz:** Each chip orthogonalizes `1/8` of the 2D hidden matrices and sums updates via a fused `all_reduce`.
- **Step-Boundary Sync:** Prevents async dispatch queue HBM buildup on `16 GiB` v5e chips (`503.3k tok/s`, `48.2% MFU`, `97.5%` duty cycle for `218M`; `235.9k tok/s`, `99.8%` duty cycle for `24L-321M` with activation checkpointing).

### Zero-Sudoku Transfer Experiment (`MiniAgent-24L-321M`, `17.5h` Total)
- **Model:** 24 layers, `d_model=1024`, `16` Q / `4` KV heads (GQA), `d_ff=2816` (SwiGLU), activation checkpointing (**`320.92M`** params).
- **Strict Anti-Contamination:** Filtered out every document containing `"sudoku"` from all web/math/code pre-training corpora; synthetic traces (`1.2B` tok), SFT (`93.4k` packed `T=2048` seqs), and Stage 4 DAPO-GRPO RL (`53` steps × `256` parallel multi-turn rollouts/step) used **6 strictly non-Sudoku CSP environments** (`grid_set_ops` up to 9×9 with irregular non-box groups, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, `minesweeper`). Sudoku was used **only** as the final held-out eval.
- **4-Stage Pipeline:** Stage 1 Base (`6.34B` tok, `7.5h`, FineWeb-Edu PPL `19.56`) → Stage 2 Mid-train + WSD (`8.83B` cum tok, `3.4h`, FineWeb-Edu PPL `17.28`, Code PPL `1.80`) → Stage 3 SFT (`0.9h`, val loss `0.0028`) → Stage 4 On-Policy CSP RL (`5.1h`, held-out non-Sudoku CSP solve `82.8% → 96.1%`).

### Strictly Held-Out Zero-Shot Sudoku Progression & Fair Comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Sudoku boards/seeds. For a fair comparison, **Gemma 4 E2B-it** (`5.1B` total / `E2B` effective params) was evaluated with **native thinking (`enable_thinking=True`)**, **native tool calling (`tools=[place]`)**, and a **`6,144`-token per-turn budget** to eliminate truncation (`0–1` truncated episodes per suite):

| Held-Out Sudoku Suite | `stage1_base` | `stage2_midtrain` | `stage3_sft` | **`MiniAgent-321M` (`stage4_grpo`, zero Sudoku, `192` tok/turn)** | **`Gemma 4 E2B-it`** *(native think + tools, `6144` tok/turn)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4×4 Full Play** (`7` blanks) | `62.5%` solve | `92.2%` solve | `100.0%` solve | **`100.0%` solve** (`99.8%` valid, ~`90` tok/turn) | **`100.0%` solve** (`96.6%` valid, `med 528` tok/turn, `0/16` trunc) |
| **6×6 Full Play** (`10` blanks) | `1.6%` solve | `95.3%` solve | `98.4%` solve | **`98.4%` solve** (`98.5%` valid, ~`100` tok/turn) | `93.8%` solve (`91.8%` valid, `med 1,019` tok/turn, `0/16` trunc) |
| **9×9 Easy Full Play** (`10` blanks) | `0.0%` solve | `95.0%` solve | `17.5%` solve | **`95.0%` solve** (`96.0%` valid, ~`110` tok/turn) | `87.5%` solve (`94.9%` valid, `med 1,232` tok/turn, `1/16` trunc) |
| **9×9 Medium Deduce** (`36` blanks) | `50.0%` exact | `60.4%` exact | `58.3%` exact | `63.5%` exact (`78.1%` valid, ~`110` tok/turn) | **`96.9%` exact** (`100.0%` valid, `med 2,011` tok/turn, `1/32` trunc) |

- **Summary:** Despite being **~16× smaller** (total params) and never training on Sudoku, `MiniAgent-321M` matches or edges out zero-truncation **Gemma 4 E2B-it** on all three multi-turn full-play suites (`100%` tie on 4×4, `+4.7%` on 6×6, `+7.5%` on 9×9 Easy) using **6–11× fewer tokens per turn**, while **Gemma 4 E2B-it** wins decisively (`96.9%` vs. `63.5%`) on hard 36-blank 9×9 Medium single-move deduction when allowed ~2,000 thinking tokens per move.

## Repository Structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` — `MiniAgent` architecture, RoPE/GQA/QK-Norm, activation checkpointing, chunked CE loss, SmolLM2 chat/tool formatting.
- `tpu_dist.py`, `launch_tpu.py`, `benchmark_v5e8.py` — 8-chip TorchTPU distributed launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, multi-chip `tpu-info` telemetry, and `v5litepod-8` throughput benchmarks.
- `prepare_pretrain_data.py`, `prepare_sft_data.py`, `prepare_v2_benchmark_sft.py`, `augment_sft_with_envs.py` — Streaming pre-training tokenization and SFT packing pipelines.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` — 6 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered data prep, and 8-chip on-policy CSP DAPO-GRPO RL trainer.
- `sudoku_eval.py`, `eval_gemma4_native.py`, `eval_gemma4_notrunc.py` — Strictly held-out 4-suite Sudoku evaluation harness and zero-truncation Gemma 4 E2B-it native thinking + tool-calling comparison scripts.
- `train_pretrain.py` — Stage 1 Base Pre-training & Stage 2 Mid-training with 8-way sharded Muon+AdamW, WSD schedule, and TPU telemetry/W&B logging.
- `train_sft.py` — Stage 3 Assistant-masked Agentic/CSP SFT (multi-chip DDP).
- `benchmark_envs.py`, `benchmark_rollout.py`, `generation.py`, `train_grpo.py` — Standard open-source RL environments (ALFWorld, BFCL v4 Multi-Turn & Single-Turn, MBPP Sandbox, Countdown-3to4, Reasoning-Gym), dual-bucket static KV-cache TPU generator, and Verified-Only Dr.GRPO + DAPO RL trainer.
- `eval_suite.py` — Multi-stage evaluation across Val PPL, zero-shot MC benchmarks, GSM8K, BFCL v4 Single-Turn & Multi-Turn, ALFWorld seen/unseen, MBPP, Countdown-3to4, and Reasoning-Gym.
- `tools_env.py`, `rl_envs.py` — Calculator/tool execution helpers and legacy stateful environment definitions.
