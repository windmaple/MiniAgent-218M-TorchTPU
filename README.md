# Gemma 3 270M (random init, 0% CSP in pretrain & midtrain) - zero-Sudoku CSP transfer

From-scratch **randomly initialized Gemma 3 270M** (`268,098,176` total / `100,326,016` non-embedding parameters, official `262,144` SentencePiece vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Pure-base pre-training with 0% CSP -> Pure mid-training & 2048 context extension + WSD decay with 0% CSP -> Interactive non-Sudoku CSP SFT -> Pure on-policy non-Sudoku GRPO RL**) in **`18.73 hours`** pure training time (strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out 264-board Sudoku benchmark** (zero Sudoku data in any stage) across all 4 stage checkpoints and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (Gemma 3 270M, randomly initialized)
- **Exact `Gemma3ForCausalLM` 270M architecture** (verified `0.00e+00` max abs logit diff vs. HuggingFace `Gemma3ForCausalLM` and exact parameter count `268,098,176` total / `100,326,016` non-embedding):
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (`5, 11, 17`, `rope_base=1,000,000`).
  - **4 `Gemma3RMSNorm`s per layer** (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`, `(1.0 + weight)` formulation initialized to zeros) + **QK-Norm** (`q_norm`, `k_norm` of dim `256`).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 0%-CSP pretrain & midtrain 4-stage pipeline (18.73 hours on `v5litepod-8`)
- **Single-chunk compiled CE & GRPO kernels (`ce_one_chunk_fwd_bwd`, `grpo_one_chunk_fwd_bwd`, `ce_one_chunk_eval`, `lp_one_chunk`):** Compiling one `[N_c, 262144]` chunk indexed by pre-allocated static TPU scalar tensors `c_idx` and looping in Python avoids overlapping FP32 logit buffers in `16 GiB` HBM per chip and donates `tok_emb.weight.grad` in-place.
- **Stage 1 pure-base pre-training (`0%` synthetic CSP, `33,750` steps, `8.8474B` tokens in `7.51h`):** Trained strictly on natural web, encyclopedic, math, and code corpora (`fineweb_edu=0.52`, `cosmopedia=0.19`, `finemath=0.22`, `code=0.07`; `~330k-334k tok/s`, `36.4%-36.9%` MFU, `step=1` random-init loss `12.6017`). Final Val PPL: `FineWeb-Edu=23.86`, `Cosmopedia=8.16`, `FineMath=7.99`, `Code=2.55`. Held-out Sudoku score: **`0.00%`** (`264/264` truncations).
- **Stage 2 pure mid-training & 2048 context extension + WSD cosine decay (`0%` synthetic CSP, `19,000` steps, `13.8281B` cumulative tokens in `4.56h`):** Context extended to `T=2048` on up-weighted math/encyclopedic/code data (`fineweb_edu=0.30`, `cosmopedia=0.24`, `finemath=0.34`, `code=0.12`) with cosine LR decay to `0.05` (`~308k tok/s`, `34.8%` MFU). Final Val PPL: **`FineWeb-Edu=21.12`**, **`Cosmopedia=6.47`**, **`FineMath=6.31`**, **`Code=2.03`**. Held-out Sudoku score: **`0.00%`** (`264/264` truncations).
- **Stage 3 interactive non-Sudoku CSP SFT (`7.0` epochs, `12,285` steps in `1.68h` / `100.9m`):** Assistant-masked trajectory tuning from the cold `0%`-CSP base (`lr=2.5e-4`, `wd=0.02`, `min_lr_ratio=0.05`) on `112,362` packed `2048`-token trajectories across the 7 non-Sudoku CSPs; `val_loss` dropped monotonically from **`0.9210` -> `0.0196`** (`best.pt`).
- **Stage 4 pure on-policy non-Sudoku CSP GRPO RL (`180` steps in `4.98h` / `298.9m`):**
  - Anchored to a fixed SFT reference (`ref_refresh_every=0`, `lr=3.0e-6`, `kl_beta=0.08`), keeping KL strictly bounded at **`0.0078`** by step 180 with zero late-stage collapse.
  - Disjoint held-out non-Sudoku CSP validation solve rate climbed steadily from **`66.25%` -> `75.00%`** (`val_mean_r`: `0.8342 -> 0.9706`, `grid_set_ops`: `18.8% -> 53.1%`, `kenken`: `75.0% -> 87.5%`), so **`best.pt == final.pt`** at step `180`.
- **Total pure training time:** `7.51h + 4.56h + 1.68h + 4.98h =` **`18.73 hours`** (`< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-sudoku-nocsp-pt).

## Zero-Sudoku anti-contamination design
- **Stages 1-2 pre-training & mid-training (`13.83B` tokens, `0%` CSP):** Strictly excluded `synthetic_csp` shards from both Stage 1 and Stage 2, and filtered every document containing `"sudoku"` (case-insensitive) out of `FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, and `Code` (`3,406` documents dropped).
- **Non-Sudoku CSP post-training (`Stages 3-4`):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Strictly held-out zero-shot Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated across all 4 training stage checkpoints on the complete **264-board held-out Sudoku suite** (`prefill_len=1536`, `max_new_tokens=512`, `0/264` truncations for Stages 3-4) alongside zero-truncation **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `80` boards, `0/80` truncations):

| Held-out Sudoku suite | `stage1_base` *(0% CSP, 264 boards)* | `stage2_midtrain` *(0% CSP, 264 boards)* | `stage3_sft` *(7.0 ep, 264 boards)* | **`Gemma 3 270M (stage4_grpo/best.pt)`** *(264 boards)* | **`Gemma 4 E2B-it`** *(80 boards, `<=16,384` tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `0.00%` (`0.0%` valid, `64/64` trunc) | **`100.0%`** (`99.78%` valid, `med 106` tok, `0/64` trunc) | **`100.0%`** (`99.78%` valid, `med 106` tok, `0/64` trunc) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` (`0.0%` valid, `64/64` trunc) | `0.00%` (`0.0%` valid, `64/64` trunc) | `95.31%` (`97.92%` valid, `med 118` tok, `0/64` trunc) | **`98.44%`** (`98.45%` valid, `med 118` tok, `0/64` trunc) | `93.75%` (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` (`0.0%` valid, `40/40` trunc) | `0.00%` (`0.0%` valid, `40/40` trunc) | `90.00%` (`94.90%` valid, `med 136` tok, `0/40` trunc) | `92.50%` (`96.16%` valid, `med 136` tok, `0/40` trunc) | **`93.75%`** (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` (`0.0%` valid, `96/96` trunc) | `0.00%` (`0.0%` valid, `96/96` trunc) | **`66.67%`** (`83.33%` valid, `med 164` tok, `0/96` trunc) | `64.58%` (`84.38%` valid, `med 163` tok, `0/96` trunc) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Clean 0% CSP -> post-training emergence:** With `synthetic_csp` removed from both pretraining and midtraining, `stage1_base` and `stage2_midtrain` solve `0.00%` (`264/264` truncations, no tool-calling or CSP format yet). Multi-epoch SFT (`7.0` epochs) from that pure language/math/code base immediately unlocks **`100.0%` (4x4)**, **`95.31%` (6x6)**, **`90.00%` (9x9 easy)**, and **`66.67%` (9x9 medium exact 1st move)** with `0/264` truncations.
  - **GRPO with fixed reference improves play & validity without KL drift:** Keeping the reference fixed (`ref_refresh_every=0`) eliminated Stage 4 divergence (`kl=0.0078` at step 180) and boosted zero-shot play from `stage3_sft` to **`98.44%` (`63/64`) on 6x6** (`+3.13pp`), **`92.50%` (`37/40`) on 9x9 easy** (`+2.50pp`), and `84.38%` valid moves on 9x9 medium (`+1.05pp`).
  - **Outperforms Gemma 4 E2B-it on 6x6 play and ties on 4x4 play:** Randomly initialized Gemma 3 270M (`stage4_grpo/best.pt`) reaches **`100.0%` on 4x4**, **`98.44%` on 6x6** (`+4.69pp` above Gemma 4 E2B-it's `93.75%`), and **`92.50%` on 9x9 easy** (vs. `93.75%`), with higher valid-move rates across all three interactive play suites (`99.78%`, `98.45%`, `96.16%` vs. `96.55%`, `91.81%`, `91.67%`).
  - **5x-12.9x higher inference token efficiency:** Median tokens/turn are **`106 / 118 / 136 / 163`** vs. Gemma 4 E2B-it's **`528 / 1,019 / 1,230 / 2,107`** tokens/turn.
  - **Where capacity & deeper multi-step search still matter:** On 36-blank `9x9 medium` single-step deduction, the 270M model reaches **`64.58%`** exact 1st move (`84.38%` valid; `66.67%` after SFT) vs. **`96.88%`** (`100.0%` valid) for Gemma 4 E2B-it.

## Repository structure (src/)
- `config.py`, `model.py`, `tokenizer_utils.py` - Randomly-initialized `Gemma 3 270M` architecture (`18L x 640`, `d_ff=2048` GeGLU, `4Q/1KV` MQA `head_dim=256`, `5:1` local `sliding_window=512` / global attention, dual RoPE `10k`/`1M`, 4 `Gemma3RMSNorm`s + QK-Norm, `sqrt(640)` embed scale), single-chunk compiled CE/GRPO kernels, and official `262,144`-vocab Gemma 3 tokenizer wrapper.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered `uint32` web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer with 1-chunk compiled GRPO backward.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule, 1-chunk compiled CE) and Stage 3 assistant-masked SFT.
- `generation.py`, `sudoku_eval.py`, `eval_gemma4_notrunc.py` - Dual-bucket static KV-cache TPU generator supporting Gemma 3 hybrid sliding/global masks, strictly held-out 4-suite Sudoku evaluation harness with explicit truncation telemetry, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
