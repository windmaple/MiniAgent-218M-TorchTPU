# MiniAgent-321M (TorchTPU)

From-scratch **321M-parameter agentic reasoning Transformer** trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base Pre-training → Mid-training & 2048 Context Extension + WSD Decay → Interactive Non-Sudoku CSP SFT → Pure On-Policy Multi-Turn DAPO-GRPO RL**) in **`17.5 hours`** total—evaluated zero-shot on a **strictly held-out Sudoku benchmark** (with zero Sudoku data in any training stage) and compared head-to-head against **Gemma 4 E2B-it**.

![Training and Evaluation Summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-321M`)
- **24 layers**, `d_model=1024`, `d_ff=2816` (SwiGLU), **GQA** (`16` Q heads / `4` KV heads, `d_head=64`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), and activation checkpointing.
- **320.92M total parameters** (`270.59M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and DAPO-GRPO RL.

## 8-Chip TorchTPU Performance (`v5litepod-8`, `8 × 16 GiB` HBM, `1,576 TFLOPS BF16`)
- **Multi-Chip Optimizations:** Single fused BF16 `torch.distributed._functional_collectives.all_reduce` (`17.5 ms` over ICI, zero graph breaks inside `torch.compile`), 8-way sharded Muon Newton-Schulz, and step-boundary sync (`torch.accelerator.synchronize()`) to prevent async queue HBM pressure on `16 GiB` v5e chips.
- **Stage 1 Base Pre-training (`T=1024, B/chip=8, CH=8, GA=4`, `262,144` global tok/step):** `236–238k tok/s` (`33.5%` MFU / ~`44.5%` raw FLOPS incl. recompute), **`76–79%` HBM**, **`97–99.8%` duty cycle** (`6.344B` tokens in `7.53h`; Val PPL: `FineWeb-Edu=19.56`, `FineMath=7.04`, `Code=2.22`, `CSP=1.08`).
- **Stage 2 Mid-training & WSD Decay (`T=2048, B/chip=4, CH=8, GA=4`, `262,144` global tok/step):** `209–211k tok/s` (`33.6%` MFU), **`62–76%` HBM**, **`97.4–99.5%` duty cycle** (`8.834B` cumulative tokens in `3.36h`; Val PPL: **`FineWeb-Edu=17.28`**, **`FineMath=5.64`**, **`Code=1.80`**, **`CSP=1.05`**).
- **Stage 3 Interactive Non-Sudoku CSP SFT (`T=2048, B/chip=4, CH=8, GA=2`):** `204k tok/s` (`3.0` epochs / `573.7M` tokens on `93.4k` assistant-masked trajectories in `0.89h`; `val_loss: 0.0093 → 0.0028`).
- **Stage 4 Pure On-Policy Non-Sudoku CSP DAPO-GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1536`):** `53` steps (`13,568` rollouts in `5.07h`); held-out non-Sudoku CSP validation solve rate jumped from `82.8%` → **`96.1%`** (`grid_set_ops` 4×4–9×9: `50.0%` → **`100.0%`**).

## Zero-Sudoku Anti-Contamination Design
- **Web/Math/Code Pre-training (`6.1B` tokens):** Every document containing `"sudoku"` (case-insensitive) was filtered out during tokenization (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, `Code`).
- **Non-Sudoku CSP Curriculum (`1.2B` synthetic traces + `93.4k` SFT seqs + Stage 4 RL):** Built around **6 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** (`grid_set_ops` with irregular non-box groups up to 9×9, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, `minesweeper`).
- **Sudoku** was strictly held out and used **only** as the final Stage 5 evaluation suite.

## Strictly Held-Out Zero-Shot Sudoku Progression & Fair Comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Sudoku boards and seeds. For a fair comparison, **Gemma 4 E2B-it** (`5.1B` total / `E2B` effective params) was evaluated with **native thinking (`enable_thinking=True`)**, **native tool calling (`tools=[place]`)**, and a **`6,144`-token per-turn budget** to eliminate truncation (`0–1` truncated episodes per suite):

| Held-Out Sudoku Suite | `stage1_base` | `stage2_midtrain` | `stage3_sft` | **`MiniAgent-321M` (`stage4_grpo`, zero Sudoku, ≤`192` tok/turn)** | **`Gemma 4 E2B-it`** *(native think + tools, ≤`6144` tok/turn)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4×4 Full Play** (`7` blanks) | `62.5%` solve | `92.2%` solve | `100.0%` solve | **`100.0%` solve** (`99.8%` valid, ~`90` tok/turn) | **`100.0%` solve** (`96.6%` valid, `med 528` tok/turn, `0/16` trunc) |
| **6×6 Full Play** (`10` blanks) | `1.6%` solve | `95.3%` solve | `98.4%` solve | **`98.4%` solve** (`98.5%` valid, ~`100` tok/turn) | `93.8%` solve (`91.8%` valid, `med 1,019` tok/turn, `0/16` trunc) |
| **9×9 Easy Full Play** (`10` blanks) | `0.0%` solve | `95.0%` solve | `17.5%` solve | **`95.0%` solve** (`96.0%` valid, ~`110` tok/turn) | `87.5%` solve (`94.9%` valid, `med 1,232` tok/turn, `1/16` trunc) |
| **9×9 Medium Deduce** (`36` blanks) | `50.0%` exact | `60.4%` exact | `58.3%` exact | `63.5%` exact (`78.1%` valid, ~`110` tok/turn) | **`96.9%` exact** (`100.0%` valid, `med 2,011` tok/turn, `1/32` trunc) |

- **Key Takeaway:** Despite being **~16× smaller** (total params) and never seeing Sudoku during training, `MiniAgent-321M` matches or outperforms zero-truncation **Gemma 4 E2B-it** across all three multi-turn full-play suites (`100%` tie on 4×4, **`+4.7%`** on 6×6, **`+7.5%`** on 9×9 Easy) using **6–11× fewer tokens per turn**, while **Gemma 4 E2B-it** wins decisively (**`96.9%`** vs. `63.5%`) on hard 36-blank 9×9 Medium single-move deduction when allowed ~2,000 thinking tokens per move.

## Repository Structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` — `MiniAgent-321M` architecture (24L×1024, RoPE/GQA/QK-Norm, activation checkpointing, chunked CE loss) and SmolLM2 chat/tool formatting.
- `tpu_dist.py`, `launch_tpu.py`, `benchmark_v5e8.py` — 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, multi-chip `tpu-info` telemetry, and `v5litepod-8` throughput benchmarks.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` — 6 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered web/CSP/SFT data prep, and 8-chip on-policy CSP DAPO-GRPO RL trainer.
- `sudoku_eval.py`, `eval_gemma4_native.py`, `eval_gemma4_notrunc.py` — Strictly held-out 4-suite Sudoku evaluation harness and zero-truncation Gemma 4 E2B-it native thinking + tool-calling comparison scripts.
- `train_pretrain.py`, `train_sft.py` — Multi-chip Stage 1–2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule) and Stage 3 assistant-masked SFT.
- `generation.py`, `tools_env.py`, `benchmark_envs.py`, `benchmark_rollout.py`, `train_grpo.py`, `eval_suite.py` — Dual-bucket static KV-cache TPU generator and general agentic benchmark/RL suite.
