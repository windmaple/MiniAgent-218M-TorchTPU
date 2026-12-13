# Gemma 3 270M (random init, pure base pretrain) - zero-Sudoku CSP transfer

From-scratch **randomly initialized Gemma 3 270M** (`268,098,176` total / `100,326,016` non-embedding parameters, official `262,144` SentencePiece vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Pure-base pre-training with 0% CSP -> Non-Sudoku CSP mid-training & 2048 context extension + WSD decay -> Gentle non-Sudoku CSP SFT -> Pure on-policy non-Sudoku GRPO RL**) in **`18.92 hours`** pure training time (strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out Sudoku benchmark** (zero Sudoku data in any stage) across all 4 stage checkpoints and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (Gemma 3 270M, randomly initialized)
- **Exact `Gemma3ForCausalLM` 270M architecture** (verified `0.00e+00` max abs logit diff vs. HuggingFace `Gemma3ForCausalLM` and exact parameter count `268,098,176` total / `100,326,016` non-embedding):
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (`5, 11, 17`, `rope_base=1,000,000`).
  - **4 `Gemma3RMSNorm`s per layer** (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`, `(1.0 + weight)` formulation initialized to zeros) + **QK-Norm** (`q_norm`, `k_norm` of dim `256`).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## Pure-base 4-stage training pipeline (18.92 hours on `v5litepod-8`)
- **Single-chunk compiled CE & GRPO kernels (`ce_one_chunk_fwd_bwd`, `grpo_one_chunk_fwd_bwd`, `ce_one_chunk_eval`, `lp_one_chunk`):** Compiling one `[N_c, 262144]` chunk indexed by pre-allocated static TPU scalar tensors `c_idx` and looping in Python avoids overlapping FP32 logit buffers in `16 GiB` HBM per chip and donates `tok_emb.weight.grad` in-place.
- **Stage 1 pure-base pre-training (`0%` synthetic CSP, `33,300` steps, `8.7294B` tokens in `7.502h`):** Trained strictly on web, encyclopedic, math, and code corpora (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, `"sudoku"`-filtered `Code`; `~328k tok/s`, `35.6%-36.3%` MFU, `step=1` random-init loss `12.6018`). Final Val PPL: `FineWeb-Edu=24.21`, `Cosmopedia=8.27`, `FineMath=7.86`, `Code=2.44`. Held-out Sudoku score: **`0.0%`** across all 264 boards (confirming zero Sudoku/CSP leakage in base pretraining).
- **Stage 2 mid-training & 2048 context extension + WSD cosine decay (`26,500` steps, `15.6762B` cumulative tokens in `6.334h`):** Context extended to `T=2048`, introducing `synthetic_csp=0.50` across 7 non-Sudoku CSPs with cosine LR decay to `0.05` (`~307k-308k tok/s`). Final Val PPL: **`FineWeb-Edu=21.95`**, **`Cosmopedia=7.15`**, **`FineMath=6.53`**, **`Code=2.06`**, **`Synthetic CSP=1.08`**.
- **Stage 3 gentle non-Sudoku CSP SFT (`1.0` epoch, `1,755` steps in `0.262h` / `15.7m`):** Assistant-masked trajectory tuning at `lr=3e-5`; `val_loss` converged smoothly from `0.0222` to `0.0202` (`best.pt`).
- **Stage 4 pure on-policy non-Sudoku GRPO RL (`184` steps in `4.820h` / `289.2m`):**
  - `stage4_grpo/best.pt` was selected strictly by disjoint non-Sudoku CSP validation at `step=15` (`val_acc=79.37%` vs. `62.50%` at `step=0`, `val_mean_r=1.0458`, `kl=0.0038`).
  - Continuing past step 120 after periodic reference-policy refreshes caused late-stage KL drift (`kl` climbed to `0.6757` by step 184) and degraded `final.pt`, whereas validation-gated `best.pt` maintained `100.0%` format compliance and `0/264` truncations across all held-out Sudoku boards.
- **Total pure training time:** `7.502h + 6.334h + 0.262h + 4.820h =` **`18.92 hours`** (`< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-sudoku-purebase).

## Zero-Sudoku anti-contamination design
- **Web/math/code pre-training:** Every document containing `"sudoku"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, and `Code` (`3,406` documents dropped).
- **Non-Sudoku CSP curriculum (`Stage 2-4`):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Strictly held-out zero-shot Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated across all 4 training stage checkpoints on the complete **264-board held-out Sudoku suite** (`prefill_len=1536`, `max_new_tokens=512`, `0/264` truncations for Stages 2-4) alongside zero-truncation **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `80` boards, `0/80` truncations):

| Held-out Sudoku suite | `stage1_base` *(264 boards)* | `stage2_midtrain` *(264 boards)* | `stage3_sft` *(264 boards)* | **`Gemma 3 270M (stage4_grpo/best.pt)`** *(264 boards)* | **`Gemma 4 E2B-it`** *(80 boards, `<=16,384` tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `90.62%` (`94.03%` valid, `med 95` tok, `0/64` trunc) | `96.88%` (`97.99%` valid, `med 106` tok, `0/64` trunc) | **`100.0%`** (`99.78%` valid, `med 106` tok, `0/64` trunc) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `21.88%` (`62.72%` valid, `med 136` tok, `0/64` trunc) | `23.44%` (`62.39%` valid, `med 133` tok, `0/64` trunc) | `90.62%` (`95.42%` valid, `med 133` tok, `0/64` trunc) | **`93.75%`** (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` (`0.0%` valid, `40/40` trunc) | `92.50%` (`96.98%` valid, `med 163` tok, `0/40` trunc) | `17.50%` (`59.20%` valid, `med 163` tok, `0/40` trunc) | **`95.00%`** (`96.25%` valid, `med 163` tok, `0/40` trunc) | `93.75%` (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` (`0.0%` valid, `96/96` trunc) | `53.12%` (`79.17%` valid, `med 163` tok, `0/96` trunc) | `55.21%` (`77.08%` valid, `med 183` tok, `0/96` trunc) | `51.04%` (`79.17%` valid, `med 186` tok, `0/96` trunc) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Stage-by-stage zero-shot emergence:** Pure web/math/code pretraining (`stage1_base`, `0%` CSP) solves `0.00%` across all 264 Sudoku boards (`264/264` truncations, no tool syntax or reasoning format). Introducing non-Sudoku CSP midtraining (`stage2_midtrain`) eliminates truncations completely (`0/264`) and jumps immediately to **`90.62%` (4x4)**, **`92.50%` (9x9 easy)**, and **`53.12%` (9x9 medium exact 1st move)**.
  - **Stage 3 SFT vs. Stage 4 GRPO RL:** Gentle 1-epoch SFT (`stage3_sft`) nudges 4x4 (`96.88%`) and 9x9 medium (`55.21%`) up slightly while exhibiting transient mode narrowing on 9x9 easy (`17.50%`), whereas just 15 steps of disjoint non-Sudoku GRPO (`stage4_grpo/best.pt`) restores and surges zero-shot solve rates by **`+67.18pp` on 6x6** (`23.44% -> 90.62%`) and **`+77.50pp` on 9x9 easy** (`17.50% -> 95.00%`).
  - **Competitive with and faster/leaner than Gemma 4 E2B-it:** On the 264-board evaluation with `0/264` truncations, randomly initialized Gemma 3 270M (`stage4_grpo/best.pt`) solves **`100.0%` (`64/64`) on 4x4**, **`90.62%` (`58/64`) on 6x6**, and **`95.00%` (`38/40`) on 9x9 easy** vs. Gemma 4 E2B-it's `100.0%`, `93.75%`, and `93.75%` (`0/80` truncations), with higher move validity across all three play suites (`99.78%`, `95.42%`, `96.25%` vs. `96.55%`, `91.81%`, `91.67%`).
  - **5x-11.3x higher inference token efficiency:** Median tokens/turn are **`106 / 133 / 163 / 186`** vs. Gemma 4 E2B-it's **`528 / 1,019 / 1,230 / 2,107`** tokens/turn.
  - **Where capacity & RL horizon still matter:** On 36-blank `9x9 medium` single-step deduction, the 270M pure-base model reaches **`51.04%`** exact 1st move (`79.17%` valid) on 96 boards vs. **`96.88%`** (`100.0%` valid) for Gemma 4 E2B-it.

## Repository structure (src/)
- `config.py`, `model.py`, `tokenizer_utils.py` - Randomly-initialized `Gemma 3 270M` architecture (`18L x 640`, `d_ff=2048` GeGLU, `4Q/1KV` MQA `head_dim=256`, `5:1` local `sliding_window=512` / global attention, dual RoPE `10k`/`1M`, 4 `Gemma3RMSNorm`s + QK-Norm, `sqrt(640)` embed scale), single-chunk compiled CE/GRPO kernels, and official `262,144`-vocab Gemma 3 tokenizer wrapper.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered `uint32` web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer with 1-chunk compiled GRPO backward.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule, 1-chunk compiled CE) and Stage 3 assistant-masked SFT.
- `generation.py`, `sudoku_eval.py`, `eval_gemma4_notrunc.py` - Dual-bucket static KV-cache TPU generator supporting Gemma 3 hybrid sliding/global masks, strictly held-out 4-suite Sudoku evaluation harness with explicit truncation telemetry, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
