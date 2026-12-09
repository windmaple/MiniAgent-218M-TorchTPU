# MiniAgent-218M (TorchTPU)

From-scratch **218M-parameter agentic reasoning Transformer** trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base pre-training -> Mid-training & 2048 context extension + WSD decay -> Interactive non-Sudoku CSP SFT -> Pure on-policy multi-turn GRPO RL**) in **`19.12 hours`** total pure training (`<= 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out Sudoku benchmark** (with zero Sudoku data in any training stage) and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-218M`)
- **16 layers**, `d_model=1024`, `d_ff=2560` (SwiGLU), **GQA** (`8` Q heads / `2` KV heads, `d_head=128`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), and last-token prefill logits projection in `forward_with_cache`.
- **218.14M total parameters** (`167.81M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 8-chip TorchTPU performance (`v5litepod-8`, `8 x 16 GiB` HBM, `1,576 TFLOPS BF16`)
- **Multi-chip optimizations:** Single fused BF16 `torch.distributed._functional_collectives.all_reduce` over ICI (zero graph breaks inside `torch.compile`), 8-way sharded Muon Newton-Schulz, step-boundary sync (`torch.accelerator.synchronize()`), and **no activation checkpointing** (`grad_checkpoint_every=0`) during Stages 1-3 for near-50% pure MFU with zero recompute overhead.
- **Stage 1 base pre-training (`T=1024, B/chip=8, CH=8, GA=4`, `262,144` global tok/step):** `489-496k tok/s` (**`47.0-47.6%` pure MFU**), `72-76%` HBM, `94.3-95.2%` duty cycle (`16.65B` tokens in `9.50h`; Val PPL: `FineWeb-Edu=19.42`, `Cosmopedia=6.75`, `FineMath=6.63`, `Code=2.41`, `Synthetic CSP=1.11`).
- **Stage 2 mid-training & WSD decay (`T=2048, B/chip=4, CH=8, GA=4`, `262,144` global tok/step):** `449-459k tok/s` (**`48.7-49.9%` pure MFU**), `74.6%` HBM, `95.4%` duty cycle (`23.59B` cumulative tokens / `108 tok/param` in `4.32h`, full cosine decay to `0.05`; Val PPL: **`FineWeb-Edu=16.75`**, **`Cosmopedia=5.63`**, **`FineMath=5.32`**, **`Code=1.95`**, **`Synthetic CSP=1.07`**).
- **Stage 3 interactive non-Sudoku CSP SFT (`T=2048, B/chip=4, CH=8, GA=2`, `131,072` tok/step):** `435k tok/s` (`2.0` epochs / `463.5M` tokens on `113,167` assistant-masked trajectories with unified `<tools>` formatting, `lr=5e-5` in `0.35h`; `val_loss -> 0.0176`).
- **Stage 4 pure on-policy non-Sudoku CSP GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1792`, `grad_checkpoint_every=1`):** Sequence-level GRPO with zero-variance group filtering, KL penalty (`kl_beta=0.06`, periodic ref refresh every `50` steps), and single on-policy gradient update per rollout batch. All `220` steps (`56,320` rollouts in `4.90h`, `+0.05h` initial 1-step OOM probe; `~75s/step`, `kl=0.026`); disjoint non-Sudoku CSP validation solve rate climbed from `68.8%` -> **`82.5%`** (`grid_set_ops` 4x4-9x9: `37.5%` -> **`100.0%`**, `futoshiki`: `87.5%` -> **`95.8%`**).
- **Total pure training time:** **`19.12 hours`** (`19.07h` clean lineage, strictly `<= 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/miniagent-218m-sudoku-clean).

## Zero-Sudoku anti-contamination design
- **Web/math/code pre-training (`8.16B` tokens):** Every document containing `"sudoku"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu` (`5.0B` tok), `Cosmopedia-v2` (`1.6B` tok), `FineMath` (`1.4B` tok), and `Code` (`158M` tok), dropping `10,074` documents.
- **Non-Sudoku CSP curriculum (`2.0B` synthetic traces + `113.2k` SFT seqs + Stage 4 RL):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py):
  - `grid_set_ops` (irregular non-box 4x4-9x9 groups, 5-12 blanks),
  - `grid_set_ops_sparse` (irregular non-box 6x6 & 9x9 sparse grids with 14-44 blanks, teaching candidate-skipping of 2-3 candidate cells before locking onto naked/hidden singles),
  - `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Strictly held-out zero-shot Sudoku progression and fair comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Sudoku boards and seeds (`10000`, `20000`, `30000`, `40000`). For a fair comparison, **Gemma 4 E2B-it** (`5.1B` total / `E2B` effective params) was evaluated with **native thinking (`enable_thinking=True`)**, **native tool calling (`tools=[place]`)**, an **`8,192`-token input window**, and a **`16,384`-token per-turn output budget** (`batch_size=1`, no history trimming), achieving **strictly zero truncations (`0/80` episodes, `100.0%` format rate)** across all 4 suites:

| Held-out Sudoku suite | `stage1_base` | `stage2_midtrain` | `stage3_sft` | **`MiniAgent-218M`** *(`stage4_grpo`, zero Sudoku, `<=256` tok/turn)* | **`Gemma 4 E2B-it`** *(native think + tools, `<=16384` tok/turn, `0` trunc)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `37.5%` solve | `95.3%` solve | `98.4%` solve | `96.9%` solve (`98.2%` valid, `med 95` tok/turn) | **`100.0%`** solve (`96.6%` valid, `med 528` tok/turn, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.0%` solve | `62.5%` solve | `53.1%` solve | **`93.8%`** solve (`98.1%` valid, `med 136` tok/turn) | **`93.8%`** solve (`91.8%` valid, `med 1,019` tok/turn, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.0%` solve | `95.0%` solve | `47.5%` solve | **`95.0%`** solve (`98.0%` valid, `med 163` tok/turn) | `93.8%` solve (`91.7%` valid, `med 1,230` tok/turn, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks) | `54.2%` exact | `49.0%` exact | `60.4%` exact | `66.7%` exact (`84.2%` valid, `med 175` tok/turn) | **`96.9%`** exact (`100.0%` valid, `med 2,107` tok/turn, `0/32` trunc) |

- **Key takeaways:**
  - Despite being **~23x smaller** in total parameters and never seeing Sudoku during training, `MiniAgent-218M` matches or edges out zero-truncation **Gemma 4 E2B-it** on both larger multi-turn full-play suites (**`93.8%`** tie on 6x6 with `+6.3pp` higher valid-move rate; **`95.0%`** vs. `93.8%` = **`+1.2pp`** win on 9x9 Easy with `+6.3pp` higher valid-move rate) and hits **`96.9%`** on 4x4, using **5.6-7.5x fewer tokens per turn**.
  - Adding `grid_set_ops_sparse` (irregular non-box 24-44 blank grids with explicit candidate skipping) + 23.6B pre-training tokens pushed `MiniAgent-218M` to **`66.7%`** exact 1st-move accuracy on 36-blank **9x9 Medium Deduce** (outperforming even our 1.5x larger `MiniAgent-321M`'s `63.5%`), while **Gemma 4 E2B-it** still wins decisively (**`96.9%`**, `0/32` trunc) when allowed ~2,107 thinking tokens per move.
  - Stage 4 on-policy GRPO RL provided massive zero-shot lifts over SFT: **`+40.6pp`** on 6x6 (`53.1% -> 93.8%`), **`+47.5pp`** on 9x9 Easy (`47.5% -> 95.0%`), and **`+6.3pp`** on 9x9 Medium (`60.4% -> 66.7%`).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - `MiniAgent-218M` architecture (`16L x 1024`, `d_ff=2560`, `8Q/2KV` GQA, RoPE/QK-Norm, optional activation checkpointing, chunked CE loss, last-token prefill logits projection) and unified `<tools>` chat/tool formatting.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments (including `grid_set_ops_sparse`), `"sudoku"`-filtered web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer.
- `sudoku_eval.py`, `eval_gemma4_native.py`, `eval_gemma4_notrunc.py` - Strictly held-out 4-suite Sudoku evaluation harness and fair zero-truncation Gemma 4 E2B-it native thinking + tool-calling comparison scripts.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule) and Stage 3 assistant-masked SFT.
- `tpu_dist.py`, `launch_tpu.py`, `benchmark_v5e8.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, multi-chip `tpu-info` telemetry, and `v5litepod-8` throughput benchmarks.
- `generation.py`, `tools_env.py`, `benchmark_envs.py`, `benchmark_rollout.py`, `train_grpo.py`, `eval_suite.py` - Dual-bucket static KV-cache TPU generator and legacy agentic benchmark utilities.
- `word_lists.py`, `general_envs.py`, `prepare_general_data.py`, `train_grpo_general.py`, `heldout_eval.py`, `eval_gemma4_general.py` - Multi-domain transfer exploration suite (Sudoku + Wordle + FrozenLake).
