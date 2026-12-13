# Gemma 3 270M (random init, pure base pretrain) - zero-Sudoku CSP transfer

From-scratch **randomly initialized Gemma 3 270M** (`268,098,176` total / `100,326,016` non-embedding parameters, official `262,144` SentencePiece vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Pure-base pre-training with 0% CSP -> Non-Sudoku CSP mid-training & 2048 context extension + WSD decay -> Gentle non-Sudoku CSP SFT -> Pure on-policy non-Sudoku GRPO RL**) in **`18.92 hours`** pure training time (strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out Sudoku benchmark** (zero Sudoku data in any stage) and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (Gemma 3 270M, randomly initialized)
- **Exact `Gemma3ForCausalLM` 270M architecture** (verified `0.00e+00` max abs logit diff vs. HuggingFace `Gemma3ForCausalLM` and exact parameter count `268,098,176` total / `100,326,016` non-embedding):
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (`5, 11, 17`, `rope_base=1,000,000`).
  - **4 `Gemma3RMSNorm`s per layer** (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`, `(1.0 + weight)` formulation initialized to zeros) + **QK-Norm** (`q_norm`, `k_norm` of dim `256`).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## Pure-base 4-stage training pipeline (18.92 hours on `v5litepod-8`)
- **Single-chunk compiled CE & GRPO kernels (`ce_one_chunk_fwd_bwd`, `grpo_one_chunk_fwd_bwd`, `ce_one_chunk_eval`, `lp_one_chunk`):** Compiling one `[N_c, 262144]` chunk indexed by pre-allocated static TPU scalar tensors `c_idx` and looping in Python avoids overlapping FP32 logit buffers in `16 GiB` HBM per chip and donates `tok_emb.weight.grad` in-place.
- **Stage 1 pure-base pre-training (`0%` synthetic CSP, `33,300` steps, `8.7294B` tokens in `7.502h`):** Trained strictly on web, encyclopedic, math, and code corpora (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, `"sudoku"`-filtered `Code`; `~328k tok/s`, `35.6%-36.3%` MFU, `step=1` random-init loss `12.6018`). Final Val PPL: `FineWeb-Edu=24.21`, `Cosmopedia=8.27`, `FineMath=7.86`, `Code=2.44`. Held-out Sudoku score: **`0.0%`** across all suites (confirming zero Sudoku/CSP leakage in base pretraining).
- **Stage 2 mid-training & 2048 context extension + WSD cosine decay (`26,500` steps, `15.6762B` cumulative tokens in `6.334h`):** Context extended to `T=2048`, introducing `synthetic_csp=0.50` across 7 non-Sudoku CSPs with cosine LR decay to `0.05` (`~307k-308k tok/s`). Final Val PPL: **`FineWeb-Edu=21.95`**, **`Cosmopedia=7.15`**, **`FineMath=6.53`**, **`Code=2.06`**, **`Synthetic CSP=1.08`**.
- **Stage 3 gentle non-Sudoku CSP SFT (`1.0` epoch, `1,755` steps in `0.262h` / `15.7m`):** Assistant-masked trajectory tuning at `lr=3e-5`; `val_loss` converged smoothly from `0.0222` to `0.0202` (`best.pt`).
- **Stage 4 pure on-policy non-Sudoku GRPO RL (`184` steps in `4.820h` / `289.2m`):**
  - `stage4_grpo/best.pt` was selected strictly by disjoint non-Sudoku CSP validation at `step=15` (`val_acc=79.37%` vs. `62.50%` at `step=0`, `val_mean_r=1.0458`, `kl=0.0038`).
  - Continuing past step 120 after periodic reference-policy refreshes caused late-stage KL drift (`kl` climbed to `0.6757` by step 184) and degraded `final.pt`, whereas validation-gated `best.pt` maintained `100.0%` format compliance and `0` truncations across all 264/80 held-out Sudoku boards.
- **Total pure training time:** `7.502h + 6.334h + 0.262h + 4.820h =` **`18.92 hours`** (`< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-sudoku-purebase).

## Zero-Sudoku anti-contamination design
- **Web/math/code pre-training:** Every document containing `"sudoku"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, and `Code` (`3,406` documents dropped).
- **Non-Sudoku CSP curriculum (`Stage 2-4`):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Strictly held-out zero-shot Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Sudoku boards and seeds (`10000`, `20000`, `30000`, `40000`). Both **Gemma 3 270M (random init, pure base)** (`<=512` tok/turn, `0/264` & `0/80` truncations) and **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `0/80` truncations) achieved **strictly zero truncations and `100.0%` format compliance**:

| Held-out Sudoku suite | `stage1_base` *(0% CSP, full 264)* | `stage2_midtrain` *(full 264)* | `stage3_sft` *(full 264)* | **`Gemma 3 270M (pure base)`** *(`stage4_grpo/best.pt`, full 264 / matched 80)* | **`Gemma 4 E2B-it`** *(native think+tools, `<=16384` tok, matched 80)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` | `90.62%` | `96.88%` | **`100.0%`** / **`100.0%`** (`99.78%` / `100.0%` valid, `med 106` tok) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` | `21.88%` | `23.44%` | `90.62%` / **`93.75%`** (`95.42%` / `97.44%` valid, `med 133` tok) | **`93.75%`** (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` | `92.50%` | `17.50%` | `95.00%` / **`100.0%`** (`96.25%` / `97.56%` valid, `med 163` tok) | `93.75%` (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` | `53.12%` | `55.21%` | `51.04%` / `56.25%` (`79.17%` / `81.25%` valid, `med 186` / `183` tok) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Pure base -> zero-shot reasoning transfer:** Excluding synthetic CSP from Stage 1 lowers Stage 1 Sudoku solve rate to `0.0%` (`0/264`, no tool/chat structure yet), yet mid-training + gentle SFT + disjoint GRPO RL lifts performance to **`100.0%` (4x4)**, **`90.62%` (6x6)**, and **`95.0%` (9x9 easy)** on the full 264-board suite.
  - **Beats Gemma 4 E2B-it on 9x9 easy and matches on 4x4 & 6x6 (exact matched 80-board eval):** With `0/80` truncations on both models, our randomly-initialized 270M pure-base model solves **`100.0%` (`16/16`) on 4x4**, **`93.75%` (`15/16`) on 6x6**, and **`100.0%` (`16/16`) on 9x9 easy** (vs. Gemma 4 E2B-it's `100.0%`, `93.75%`, and `93.75%`), while achieving higher move validity on all three play suites (`100.0%`, `97.44%`, `97.56%` vs. `96.55%`, `91.81%`, `91.67%`).
  - **5x-11.5x higher inference token efficiency:** Median tokens/turn are **`106 / 133 / 163 / 183`** vs. Gemma 4 E2B-it's **`528 / 1,019 / 1,230 / 2,107`** tokens/turn.
  - **Stage 4 non-Sudoku GRPO delivers critical zero-shot generalization over SFT:** While gentle 1-epoch SFT saw 9x9 easy dip to `17.50%`, 15 steps of disjoint non-Sudoku GRPO jumped 6x6 by **`+67.18pp`** (`23.44% -> 90.62%`) and 9x9 easy by **`+77.50pp`** (`17.50% -> 95.00%`).
  - **Where capacity & RL horizon still matter:** On 36-blank `9x9 medium` single-step deduction (where solving naked singles reliably requires longer multi-candidate constraint elimination), the 270M pure-base model reaches **`56.25%`** exact 1st move (`81.25%` valid) on matched boards vs. **`96.88%`** (`100.0%` valid) for Gemma 4 E2B-it.

## Repository structure (src/)
- `config.py`, `model.py`, `tokenizer_utils.py` - Randomly-initialized `Gemma 3 270M` architecture (`18L x 640`, `d_ff=2048` GeGLU, `4Q/1KV` MQA `head_dim=256`, `5:1` local `sliding_window=512` / global attention, dual RoPE `10k`/`1M`, 4 `Gemma3RMSNorm`s + QK-Norm, `sqrt(640)` embed scale), single-chunk compiled CE/GRPO kernels, and official `262,144`-vocab Gemma 3 tokenizer wrapper.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered `uint32` web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer with 1-chunk compiled GRPO backward.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule, 1-chunk compiled CE) and Stage 3 assistant-masked SFT.
- `generation.py`, `sudoku_eval.py`, `eval_gemma4_notrunc.py` - Dual-bucket static KV-cache TPU generator supporting Gemma 3 hybrid sliding/global masks, strictly held-out 4-suite Sudoku evaluation harness with explicit truncation telemetry, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
