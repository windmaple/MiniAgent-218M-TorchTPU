# MiniAgent-218M (0% CSP in pretrain & midtrain, TorchTPU)

From-scratch **218M-parameter agentic reasoning Transformer** (`218.14M` total / `167.81M` non-embedding parameters, `49,152` SmolLM2 BPE vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Pure-base pre-training with 0% CSP -> Pure mid-training & 2048 context extension + WSD decay with 0% CSP -> Interactive non-Sudoku CSP SFT -> Pure on-policy non-Sudoku GRPO RL**) in **`18.68 hours`** total pure training time (`<= 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out 264-board Sudoku benchmark** (with zero Sudoku data in any stage) across all 4 stage checkpoints and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-218M`)
- **16 layers**, `d_model=1024`, `d_ff=2560` (SwiGLU), **GQA** (`8` Q heads / `2` KV heads, `d_head=128`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), and last-token prefill logits projection in `forward_with_cache`.
- **218.14M total parameters** (`167.81M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 0%-CSP pretrain & midtrain 4-stage pipeline (18.68 hours on `v5litepod-8`, `1,576 TFLOPS BF16`)
- **Multi-chip optimizations:** Single fused BF16 `torch.distributed._functional_collectives.all_reduce` over ICI (zero graph breaks inside `torch.compile`), 8-way sharded Muon Newton-Schulz, step-boundary sync (`torch.accelerator.synchronize()`), and **no activation checkpointing** (`grad_checkpoint_every=0`) during Stages 1-3.
- **Stage 1 pure-base pre-training (`0%` synthetic CSP, `T=1024, B/chip=8, CH=8, GA=4`, `262,144` tok/step):** `488.7k-493.3k tok/s` (**`46.8%-47.3%` pure MFU**, `95.3%` duty cycle; `49,850` steps / `13.068B` tokens across `fineweb_edu=0.52`, `cosmopedia=0.20`, `finemath=0.23`, `code=0.05` in **`7.51h`**; `step=1` random-init loss `11.0057`). Final Val PPL: `FineWeb-Edu=19.19`, `Cosmopedia=6.60`, `FineMath=6.53`, `Code=2.44`. Held-out Sudoku: **`0.00%`** (`264/264` truncations).
- **Stage 2 pure mid-training & 2048 context extension + WSD cosine decay (`0%` synthetic CSP, `T=2048, B/chip=4, CH=8, GA=4`, `262,144` tok/step):** `451.9k-458.5k tok/s` (**`49.1%-49.8%` pure MFU**, `95.3%` duty cycle; `27,500` steps / `20.277B` cumulative tokens across `fineweb_edu=0.32`, `cosmopedia=0.25`, `finemath=0.35`, `code=0.08` with cosine LR decay to `0.05` in **`4.49h`**). Final Val PPL: **`FineWeb-Edu=16.77`**, **`Cosmopedia=5.25`**, **`FineMath=5.17`**, **`Code=1.96`**. Held-out Sudoku: **`0.00%`** (`264/264` truncations).
- **Stage 3 interactive non-Sudoku CSP SFT (`7.0` epochs, `12,376` steps in `1.18h` / `71.0m`):** `430.5k tok/s` (`B/chip=4, CH=8, GA=2`), assistant-masked trajectory tuning from the cold `0%`-CSP base (`lr=2.5e-4`, `wd=0.02`, `min_lr_ratio=0.05`); `val_loss` converged monotonically from **`0.9168` -> `0.0099`** (`best.pt`).
- **Stage 4 pure on-policy non-Sudoku CSP GRPO RL (`225` steps in `5.50h` / `330.0m`, `256` parallel multi-turn rollouts/step, `32/chip`, `T=1792`, `train_B=4`, `grad_checkpoint_every=1`):**
  - Anchored to a fixed SFT reference (`ref_refresh_every=0`, `lr=3.0e-6`, `kl_beta=0.08`), keeping KL strictly bounded at **`0.0048`** at step `225`.
  - Disjoint held-out non-Sudoku CSP validation solve rate climbed steadily from **`66.25%` -> `81.25%`** (`val_mean_r`: `0.8408 -> 1.0522`, `grid_set_ops`: `34.4% -> 90.6%`, `kenken`: `58.3% -> 79.2%`), making **`best.pt == final.pt`** at step `225`.
- **Total pure training time:** `7.51h + 4.49h + 1.18h + 5.50h =` **`18.68 hours`** (`<= 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/miniagent-218m-sudoku-nocsp-pt).

## Zero-Sudoku anti-contamination design
- **Stages 1-2 pre-training & mid-training (`20.28B` tokens, `0%` CSP):** Strictly excluded `synthetic_csp` shards from both Stage 1 and Stage 2, and filtered every document containing `"sudoku"` (case-insensitive) out of `FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, and `Code` (`10,074` documents dropped).
- **Non-Sudoku CSP post-training (`Stages 3-4`):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Stage 3 SFT dataset and thinking traces
- **Size & packing:** `120,000` training episodes + `2,000` disjoint validation episodes (`8,000,000+` val seed range) generated by [prepare_data.py](src/prepare_data.py) from [csp_envs.py](src/csp_envs.py), packed into `113,167` train / `2,370` val sequences at `seq_len=2048` (`231.77M` tokens/epoch, `24.95%` assistant-only supervised token ratio, `-100` loss masking elsewhere).
- **7-family non-Sudoku CSP mixture:** `grid_set_ops` (`26%`), `grid_set_ops_sparse` (`26%`), `futoshiki` (`14%`), `kenken` (`14%`), `graph_coloring` (`8%`), `skyscrapers` (`6%`), and `minesweeper` (`6%`) - strictly zero Sudoku puzzles.
- **Programmatic thinking traces & error recovery:** Every assistant turn includes a concise, deterministic solver-derived `<think>...</think>` trace (listing row/column/group eliminations, candidate sets, or constraint checks; not distilled from another LLM) immediately preceding `<tool_call>` (`place`, `assign`, or `mark`). `22%` of episodes inject a deliberate constraint-violating move and `<tool_response>` error followed by a self-correction `<think>` turn.

## Strictly held-out zero-shot Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated across all 4 training stage checkpoints on the complete **264-board held-out Sudoku suite** (`prefill_len=1536`, `max_new_tokens=512`, `0/264` truncations for Stages 3-4) alongside zero-truncation **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `80` boards, `0/80` truncations):

| Held-out Sudoku suite | `stage1_base` *(0% CSP, 264 boards)* | `stage2_midtrain` *(0% CSP, 264 boards)* | `stage3_sft` *(7.0 ep, 264 boards)* | **`MiniAgent-218M (stage4_grpo/best.pt)`** *(264 boards)* | **`Gemma 4 E2B-it`** *(80 boards, `<=16,384` tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `0.00%` (`0.0%` valid, `64/64` trunc) | `70.31%` (`72.32%` valid, `med 124` tok, `0/64` trunc) | **`100.0%`** (`93.72%` valid, `med 121` tok, `0/64` trunc) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `0.00%` (`0.0%` valid, `64/64` trunc) | `10.94%` (`48.07%` valid, `med 142` tok, `0/64` trunc) | **`96.88%`** (`90.03%` valid, `med 139` tok, `0/64` trunc) | `93.75%` (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` (`0.0%` valid, `40/40` trunc) | `0.00%` (`0.0%` valid, `40/40` trunc) | `0.00%` (`25.93%` valid, `med 178` tok, `0/40` trunc) | `87.50%` (`90.40%` valid, `med 166` tok, `0/40` trunc) | **`93.75%`** (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` (`0.0%` valid, `96/96` trunc) | `0.00%` (`0.0%` valid, `96/96` trunc) | `34.38%` (`44.79%` valid, `med 189` tok, `0/96` trunc) | `56.25%` (`66.67%` valid, `med 186` tok, `0/96` trunc) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Dramatic Stage 4 GRPO emergence over cold-base SFT:** With `0%` CSP during pretraining and midtraining, `stage3_sft` alone leaves harder multi-turn generalization limited (`70.31%` on 4x4, `10.94%` on 6x6, `0.00%` on 9x9 easy, `34.38%` on 9x9 medium). Fixed-reference GRPO on disjoint non-Sudoku CSPs (`stage4_grpo/best.pt`) surges zero-shot performance by **`+29.69pp` on 4x4 (`100.0%`)**, **`+85.94pp` on 6x6 (`96.88%`)**, **`+87.50pp` on 9x9 easy (`87.50%`)**, and **`+21.87pp` on 9x9 medium (`56.25%`)**.
  - **Beats Gemma 4 E2B-it on 6x6 and ties on 4x4 (~23x smaller model):** With `0/264` truncations, `MiniAgent-218M` solves **`100.0%` (`64/64`) on 4x4** and **`96.88%` (`62/64`) on 6x6** (`+3.13pp` over Gemma 4 E2B-it's `93.75%`), while reaching `87.50%` on 9x9 easy vs. Gemma 4 E2B-it's `93.75%`.
  - **4.4x-11.3x higher inference token efficiency:** Median tokens/turn are **`121 / 139 / 166 / 186`** vs. Gemma 4 E2B-it's **`528 / 1,019 / 1,230 / 2,107`** tokens/turn.
  - **Impact of excluding `synthetic_csp` from 49k-vocab pretraining/midtraining:** Compared to pretrained `synthetic_csp`, keeping pretraining/midtraining `0%` CSP lowers `stage3_sft` starting play/deduction scores significantly, yet Stage 4 fixed-ref GRPO still recovers `100.0%` / `96.88%` / `87.50%` on interactive play (`9x9 medium` exact 1st move: `56.25%` vs. Gemma 4 E2B-it's `96.88%`).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - `MiniAgent-218M` architecture (`16L x 1024`, `d_ff=2560`, `8Q/2KV` GQA, RoPE/QK-Norm, optional activation checkpointing, chunked CE loss, last-token prefill logits projection) and unified `<tools>` chat/tool formatting.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments (including `grid_set_ops_sparse`), `"sudoku"`-filtered web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule) and Stage 3 assistant-masked SFT.
- `generation.py`, `sudoku_eval.py`, `eval_gemma4_notrunc.py` - Dual-bucket static KV-cache TPU generator, strictly held-out 4-suite Sudoku evaluation harness with truncation telemetry, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
