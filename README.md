# MiniAgent-366M (TorchTPU)

From-scratch **366M-parameter general agentic reasoning Transformer** trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base pre-training -> Mid-training & 2048 context extension + WSD decay -> Interactive multi-domain SFT -> Pure on-policy multi-domain DAPO-GRPO RL**) within a strict **`<= 30h` pure training budget** (`29.74h` total across all runs, `25.01h` for the final checkpoint lineage, excluding data prep and evaluation). Evaluated zero-shot across **3 strictly held-out domains - Sudoku, Wordle, and FrozenLake** (9 sub-suites, zero target-domain training data in any stage) and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-366M`)
- **28 layers**, `d_model=1024`, `d_ff=2816` (SwiGLU), **GQA** (`16` Q heads / `4` KV heads, `d_head=64`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=3072`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), full activation checkpointing (`grad_checkpoint_every=1`), and last-token prefill logits projection in `forward_with_cache` (saving `5.23 GiB` HBM during multi-turn GRPO rollouts).
- **366.01M total parameters** (`315.68M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and DAPO-GRPO RL.

## 8-chip TorchTPU performance (`v5litepod-8`, `8 x 16 GiB` HBM, `1,576 TFLOPS BF16`)
- **Multi-chip optimizations:** Single fused BF16 `torch.distributed._functional_collectives.all_reduce` over ICI (zero graph breaks inside `torch.compile`), 8-way sharded Muon Newton-Schulz, step-boundary sync (`torch.accelerator.synchronize()`), and HBM-cliff sizing (`<= 76-80%` HBM avoids XLA buffer spilling on `16 GiB` v5e chips).
- **Stage 1 base pre-training (`T=1024, B/chip=4, CH=8, GA=8`, `262,144` global tok/step):** `~200-201k tok/s` (`32.5%` MFU / `~43%` raw FLOPS incl. recompute), `76%` HBM, `95%` duty cycle (`10.368B` tokens in `14.52h`; Val PPL: `FineWeb-Edu=18.03`, `Cosmopedia=6.22`, `FineMath=6.04`, `Code=2.24`, `Synthetic General=1.07`).
- **Stage 2 mid-training & WSD decay (`T=2048, B/chip=2, CH=8, GA=8`, `262,144` global tok/step):** `~179k tok/s` (`33.0%` MFU), `80%` HBM, `94.4%` duty cycle (`14.968B` cumulative tokens in `7.26h`; `+0.27h` initial `T=3072` attempt; Val PPL: **`FineWeb-Edu=15.69`**, **`Cosmopedia=5.08`**, **`FineMath=4.79`**, **`Code=1.79`**, **`Synthetic General=1.05`**).
- **Stage 3 interactive multi-domain SFT (`T=2048, B/chip=2, CH=8, GA=2`, `65,536` tok/step):** `~174k tok/s` (`0.18h` for Stage 3c low-LR `2.5e-5` SFT on `30k` assistant-masked trajectories from `stage2_midtrain`, `val_loss: 0.0941 -> 0.0101`; `2.33h` total across Stage 3/3b/3c sweeps).
- **Stage 4 pure on-policy multi-domain DAPO-GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1792`):** `48` steps in `5.13h` (`+0.23h` aborted v1); `best.pt` saved at step `30` (`3.05h`, `65.0%` non-target 3-pillar validation solve rate) prior to late-run KL drift.
- **Total pure training time:** **`29.74 hours`** across all runs including sweeps (`<= 30.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/miniagent-general-3domain-transfer).

## Strict 3-target zero-contamination design
- **Web/math/code pre-training (`8.16B` non-synthetic tokens):** Every document containing `"sudoku"`, `"wordle"`, `"frozenlake"`, or `"frozen lake"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu` (`5.0B` tok), `Cosmopedia-v2` (`1.6B` tok), `FineMath` (`1.4B` tok), and `Code` (`158M` tok), dropping `~10,077` documents.
- **Disjoint lexical split (`word_lists.py`):** `300` held-out `wordle_eval_targets` were separated upfront and strictly excluded as targets from every training environment.
- **13 strictly non-target cognitive environments (`general_envs.py`, `2.0B` pre-train tok + SFT + Stage 4 RL):**
  - *Constraint satisfaction (zero Sudoku):* `grid_set_ops` (irregular non-box 4x4-9x9), `grid_set_ops_sparse` (6x6 & 9x9 naked + hidden singles), `futoshiki`, `kenken`, `graph_coloring`, `minesweeper`.
  - *Symbolic & lexical deduction (zero Wordle):* `code_breaker` (positional 5-digit PIN-lock & bulls/cows), `word_pattern` (1-3 round sequential crossword/lexicon queries with dynamic tool names), `hangman_deduce`, `word_ladder`.
  - *Spatial & stochastic MDP planning (zero FrozenLake):* `warehouse_nav` (4x4-9x9 deterministic grids with dynamic arbitrary-letter legends excluding `{S,F,H,G}` and no neighbor-hint crutches), `windy_cliff` (4x4-5x5 stochastic crosswind MDPs solved via exact value iteration), `key_door_maze`.
- **Sudoku, Wordle, and FrozenLake** were strictly held out and used **only** for zero-shot evaluation (`heldout_eval.py`).

## Held-out zero-shot transfer and fair comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out boards, target words, and seeds across all 9 suites. For a fair comparison, **Gemma 4 E2B-it** (`5.1B` total / `E2B` effective params) was evaluated with **native thinking (`enable_thinking=True`)**, **native tool calling (`tools=[place|guess|move]`)**, and a **`6,144`-token per-turn budget** to eliminate truncation (`0` truncated episodes across all 3 FrozenLake suites and `0-1` across all 4 Sudoku suites):

| Held-out suite (domain) | `stage1_base` | `stage2_midtrain` | `stage3c_sft` | **`MiniAgent-366M`** *(`stage4_grpo best.pt`, zero target train, `<=384` tok/turn)* | **`Gemma 4 E2B-it`** *(native think + tools, `<=6144` tok/turn)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Sudoku 4x4 full play** (`7` blanks) | `0.0%` | `60.9%` | `60.9%` | `68.8%` solve (`84.4%` cell, `med 115` tok) | **`100.0%`** solve (`0/16` trunc, `med 528` tok) |
| **Sudoku 6x6 full play** (`10` blanks) | `0.0%` | `81.3%` | `51.6%` | `71.9%` solve (`98.4%` 1st, `med 136` tok) | **`93.8%`** solve (`0/16` trunc, `med 1,019` tok) |
| **Sudoku 9x9 easy full play** (`10` blanks) | `0.0%` | `82.5%` | `87.5%` | **`90.0%`** solve (`93.5%` cell, `med 163` tok) | `87.5%` solve (`1/16` trunc, `med 1,232` tok) |
| **Sudoku 9x9 med deduce** (`36` blanks) | `0.0%` | `59.4%` | `57.3%` | `55.2%` exact 1st (`76.0%` valid, `med 162` tok) | **`96.9%`** exact 1st (`1/32` trunc, `med 2,011` tok) |
| **Wordle full play** (`6` guesses) | `0.0%` | `0.0%` | `0.0%` | `0.0%` solve (`100%` fmt, `83.8%` valid, `med 78` tok) | **`40.6%`** solve (`100%` valid, `13/32` hit 6,144-tok cap, `med 531` tok) |
| **Wordle midgame** (from 2 clues) | `0.0%` | `0.0%` | `0.0%` | `0.0%` solve (`96.9%` fmt, `82.2%` valid, `med 80` tok) | **`56.3%`** solve (`76.9%` valid, `8/32` hit 6,144-tok cap, `med 1,476` tok) |
| **FrozenLake 4x4 det** | `9.4%` | `0.0%` | `26.6%` | `26.6%` solve (`6.0` steps, `100%` fmt, `med 116` tok) | **`93.8%`** solve (`0/32` trunc, `med 240` tok) |
| **FrozenLake 8x8 det** | `0.0%` | `9.4%` | `0.0%` | `0.0%` solve (`100%` fmt, `med 116` tok) | **`71.9%`** solve (`0/32` trunc, `med 315` tok) |
| **FrozenLake 4x4 slippery** (`1/3` slip) | `0.0%` | `0.0%` | `0.0%` | `0.0%` solve (`87.9%` fmt, `med 124` tok) | **`40.6%`** solve (`0/32` trunc, `med 347` tok) |

## Key takeaways
- **Strong zero-shot CSP transfer at 14x smaller scale:** Without ever seeing Sudoku, `MiniAgent-366M` reaches **`90.0%`** solve rate on held-out **9x9 Easy Sudoku** (outperforming zero-truncation Gemma 4 E2B-it's `87.5%` using **`7.6x` fewer tokens per turn**), plus `71.9%` on 6x6 and `68.8%` on 4x4. Splitting model capacity across 3 cognitive domains trades off some 4x4/6x6 ceiling compared to our single-domain Sudoku specialist (`MiniAgent-321M`: `100% / 98.4% / 95.0%`), while preserving high 9x9 multi-turn consistency.
- **Emerging zero-shot spatial transfer on unseen ASCII legends:** Removing neighbor-hint crutches and training with randomized arbitrary-letter map legends (strictly excluding `{S,F,H,G}`) lifted **FrozenLake 4x4 deterministic** solve rate from `0.0%` (Stage 2) to **`26.6%`** (Stage 3c & Stage 4, optimal `6.0` avg steps, `100%` format compliance). Long-horizon 8x8 pathfinding and stochastic slippery-ice value iteration remain far stronger on Gemma 4 E2B-it (`71.9%` and `40.6%`).
- **Lexical constraint intersection is the hardest bottleneck at 366M scale:** `MiniAgent-366M` transfers Wordle's unseen `guess` tool call (`100%` format compliance) and generates valid 5-letter English words (`83.8%` valid), yet solves `0.0%` of held-out Wordle puzzles because intersecting multi-turn positional green/yellow/gray letter filters requires dense character-level lexical memory (`16.7%` constraint consistency vs. Gemma 4's `50.7-60.0%`). Even Gemma 4 E2B-it hits 6,144-token candidate-search loops on `13/32` Wordle Full Play episodes (`40.6%` solve).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - `MiniAgent-366M` architecture (`28L x 1024`, RoPE/GQA/QK-Norm, activation checkpointing, chunked CE loss, last-token prefill logits optimization) and unified `<tools>` chat/tool formatting.
- `word_lists.py`, `general_envs.py`, `prepare_general_data.py` - Strictly disjoint Wordle target split, 13 non-target environments across CSP/lexical/spatial pillars, and 3-target-filtered pre-train/SFT data preparation.
- `train_pretrain.py`, `train_sft.py`, `train_grpo_general.py` - 8-chip TorchTPU Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule), Stage 3 assistant-masked SFT, and Stage 4 multi-domain DAPO-GRPO RL.
- `heldout_eval.py`, `eval_gemma4_general.py` - Strictly held-out 9-suite 3-domain evaluation harness (`MiniAgent-366M`) and fair zero-truncation Gemma 4 E2B-it native thinking + tool-calling evaluator.
- `tpu_dist.py`, `launch_tpu.py`, `benchmark_v5e8.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, multi-chip `tpu-info` telemetry, and `v5litepod-8` throughput benchmarks.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py`, `sudoku_eval.py`, `eval_gemma4_native.py`, `eval_gemma4_notrunc.py` - Previous single-domain Sudoku transfer suite (`MiniAgent-321M`).
- `generation.py`, `tools_env.py`, `benchmark_envs.py`, `benchmark_rollout.py`, `train_grpo.py`, `eval_suite.py` - Dual-bucket static KV-cache TPU generator and legacy agentic benchmark utilities.
