# Gemma 3 270M (MaxText + Tunix, random init, 0% CSP in pretrain & midtrain) - zero-Sudoku CSP transfer

From-scratch **randomly initialized Gemma 3 270M** (`268,098,176` total / `100,326,016` non-embedding parameters, official `262,144` SentencePiece vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** in **JAX (`flax.nnx` only)** using **MaxText** (`0.2.7`) for pretraining & midtraining and **Tunix** (`0.1.5`) for SFT & GRPO RL across a 4-stage pipeline (**MaxText base pretraining with 0% CSP -> MaxText midtraining & 2048 context extension + WSD decay with 0% CSP -> Tunix interactive non-Sudoku CSP SFT -> Tunix on-policy non-Sudoku GRPO RL**) in **`18.97 hours`** pure training time (strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on the exact same **strictly held-out 264-board Sudoku benchmark** (zero Sudoku data in any stage) across all 4 stage checkpoints and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture and JAX/flax.nnx stack
- **Exact Gemma 3 270M architecture (randomly initialized, `flax.nnx`):**
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (`5, 11, 17`, `rope_base=1,000,000`).
  - **4 RMSNorms per layer** (`pre_attention`, `post_attention`, `pre_ffw`, `post_ffw`) + **QK-Norm** (`head_dim=256`).
- **MaxText -> Tunix `flax.nnx` bridge ([ckpt_bridge.py](src/ckpt_bridge.py)):**
  - Stages 1-2 instantiate MaxText's native `flax.nnx` Gemma 3 model (`model_name=gemma3-4b`, `override_model_config=true` with exact 270M overrides); Stages 3-4 load the converted weights into Tunix `Gemma3(ModelConfig.gemma3_270m())` (`flax.nnx`).
  - Exact parameter mapping converts `emb / sqrt(640)`, shifts every RMSNorm `scale - 1.0` (MaxText `y * scale` init `1` -> Tunix `y * (1 + scale)` init `0`), and unrolls MaxText's `6 x 3` scanned layers into Tunix's 18 layers (`268,098,176` params, verified BF16 logit parity across both sliding-window and global attention).
- **Optimizers:** Native **AdamW** (via MaxText / Optax) across all 4 stages (no custom sharded Muon required).

## 0%-CSP pretrain & midtrain 4-stage pipeline (18.97 hours on `v5litepod-8`)
- **Built-in Mosaic TPU output-head kernel (`tokamax.linear_softmax_cross_entropy_loss`):** MaxText's default `vocab_tiling_nnx_loss` materialized `one_hot(262144)` and all-reduced 671 MB FP32 head grads per tile (`29k tok/s`). Both [train_maxtext.py](src/train_maxtext.py) and [train_tunix_sft.py](src/train_tunix_sft.py) call Google's built-in `tokamax.linear_softmax_cross_entropy_loss(..., implementation="mosaic_tpu")` inside `jax.shard_map` (zero custom VJP code), achieving **`414.2k tok/s` (`45.7%` MFU)** in Stage 1 (`T=1024`) and **`242.7k tok/s`** in Stage 3 SFT (`T=2048`). *(Note: the 18.97h training run reported below originally ran with a custom chunked CE kernel at `288.7k / 284.7k / 187.0k tok/s` before `src/` was simplified to built-in `tokamax`.)*
- **Stage 1 MaxText base pretraining (`0%` synthetic CSP, `29,500` steps, `7.7332B` tokens in `7.50h`):** Trained strictly on `"sudoku"`-filtered natural web, encyclopedic, math, and code corpora (`fineweb_edu=0.52`, `cosmopedia=0.19`, `finemath=0.22`, `code=0.07`; `T=1024`, `B_dev=32`, `262,144` tok/step, AdamW `lr=1.0e-3` WSD stable, `288.7k tok/s`, `31.9%` MFU). Final Val PPL: `FineWeb-Edu=26.81`, `Cosmopedia=9.63`, `FineMath=8.28`, `Code=2.82`. Held-out Sudoku score: **`0.00%`** (`233/264` truncations).
- **Stage 2 MaxText midtraining & 2048 context extension + WSD cosine decay (`0%` synthetic CSP, `17,450` steps, `12.3077B` cumulative tokens in `4.51h`):** Context extended to `T=2048` (`B_dev=16`, `262,144` tok/step) on up-weighted math/encyclopedic/code data (`fineweb_edu=0.30`, `cosmopedia=0.24`, `finemath=0.34`, `code=0.12`) with WSD cosine LR decay (`6.0e-4 -> 3.0e-5`, `284.7k tok/s`, `32.1%` MFU). Final Val PPL: **`FineWeb-Edu=23.70`**, **`Cosmopedia=7.75`**, **`FineMath=6.65`**, **`Code=2.33`**. Held-out Sudoku score: **`0.00%`** (`191/264` truncations).
- **Stage 3 Tunix `PeftTrainer` full-weight non-Sudoku CSP SFT (`7.0` epochs, `12,285` steps in `2.44h` / `146.25m`):** Assistant-masked trajectory tuning via Tunix `PeftTrainer` (`T=2048`, `B_dev=8`, `131,072` tok/step, AdamW `lr=2.5e-4`, `wd=0.02`, `187.0k tok/s`) on the exact same `112,362` packed `2048`-token trajectories across the 7 non-Sudoku CSPs. Val loss dropped from **`0.8754` -> `0.0169`** (best at step `8,500`; final `0.0181`).
- **Stage 4 Tunix on-policy non-Sudoku CSP GRPO RL (`700` steps, `179,200` episodes in `4.52h` / `271.0m`):**
  - 8-chip data-parallel KV-cached `TunixBatchedRollout` (`jax.lax.fori_loop` inside `jax.jit`, verified token-for-token exact match vs. uncached forward past the `512` sliding window) + 16-chunk `shard_map` GRPO backward using Tunix `compute_kl_divergence(..., method="low_var_kl")` ran at **`~21s/step`** (**~4.5x faster** than TorchTPU's `~99s/step`).
  - Anchored throughout to the frozen SFT reference (`stage3_sft/best`, `ref_refresh_every=0`, `kl_beta=0.08`, `lr=3.0e-6` for steps `1..200` / `2.5e-6` for steps `201..700`), keeping KL tightly bounded (`median=0.0215`, `max=0.0611`, `final=0.0233`).
  - Disjoint 160-episode held-out non-Sudoku CSP validation solve rate climbed from **`70.00%` -> `80.63%`** (`val_mean_r`: `0.8849 -> 1.0438`, `grid_set_ops`: `53.1% -> 93.8%`, `grid_set_ops_sparse`: `37.5% -> 46.9%`, `kenken`: `75.0% -> 79.2%`), peaking at step `540` (`stage4_grpo/best`).
- **Total pure training time:** `7.503h + 4.514h + 2.438h + 4.517h =` **`18.97 hours`** (`< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-maxtext-tunix).

## Zero-Sudoku anti-contamination design
- **Stages 1-2 pretraining & midtraining (`12.31B` tokens, `0%` CSP):** Uses the exact same `"sudoku"`-filtered `uint32` shards as MiniAgent (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, `Code`; `3,406` documents dropped, `0%` synthetic CSP data in both Stage 1 and Stage 2).
- **Non-Sudoku CSP post-training (`Stages 3-4`):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation ([sudoku_eval_tunix.py](src/sudoku_eval_tunix.py)).

## Stage 3 SFT dataset and thinking traces
- **Size & packing:** `120,000` training episodes + `2,000` disjoint validation episodes (`8,000,000+` val seed range) generated by [prepare_data.py](src/prepare_data.py) from [csp_envs.py](src/csp_envs.py), packed into `112,362` train / `2,349` val sequences at `seq_len=2048` (`230.12M` tokens/epoch, `25.78%` assistant-only supervised token ratio, `-100` loss masking elsewhere).
- **7-family non-Sudoku CSP mixture:** `grid_set_ops` (`26%`), `grid_set_ops_sparse` (`26%`), `futoshiki` (`14%`), `kenken` (`14%`), `graph_coloring` (`8%`), `skyscrapers` (`6%`), and `minesweeper` (`6%`) - strictly zero Sudoku puzzles.
- **Programmatic thinking traces & error recovery:** Every assistant turn includes a concise, deterministic solver-derived `<think>...</think>` trace (listing row/column/group eliminations, candidate sets, or constraint checks; not distilled from another LLM) immediately preceding `<tool_call>` (`place`, `assign`, or `mark`). `22%` of episodes inject a deliberate constraint-violating move and `<tool_response>` error followed by a self-correction `<think>` turn.

## Strictly held-out zero-shot Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated across all 4 training stage checkpoints on the complete **264-board held-out Sudoku suite** (`prefill_len=1536`, `max_new_tokens=512`, greedy `T=0`) alongside zero-truncation **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `80` boards, `0/80` truncations):

| Held-out Sudoku suite | `stage1_base` *(MaxText 0% CSP, 264 boards)* | `stage2_midtrain` *(MaxText 0% CSP, 264 boards)* | `stage3_sft` *(Tunix 7.0 ep, 264 boards)* | **`Gemma 3 270M (Tunix stage4_grpo/best)`** *(264 boards)* | **`Gemma 4 E2B-it`** *(80 boards, `<=16,384` tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` (`0.0%` valid, `39/64` trunc) | `0.00%` (`0.0%` valid, `64/64` trunc) | `60.94%` (`81.05%` valid, `med 117` tok, `0/64` trunc) | `81.25%` (`94.74%` valid, `med 115` tok, `0/64` trunc) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` (`0.0%` valid, `58/64` trunc) | `0.00%` (`0.0%` valid, `1/64` trunc) | `35.94%` (`75.31%` valid, `med 133` tok, `0/64` trunc) | `82.81%` (`93.23%` valid, `med 133` tok, `1/64` trunc) | **`93.75%`** (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` (`0.0%` valid, `40/40` trunc) | `0.00%` (`0.0%` valid, `39/40` trunc) | `75.00%` (`84.62%` valid, `med 163` tok, `0/40` trunc) | **`95.00%`** (`96.74%` valid, `med 163` tok, `1/40` trunc) | `93.75%` (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` (`0.0%` valid, `96/96` trunc) | `0.00%` (`0.0%` valid, `87/96` trunc) | `61.46%` (`77.08%` valid, `med 181` tok, `0/96` trunc) | `65.62%` (`80.21%` valid, `med 183` tok, `0/96` trunc) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Clean 0% CSP -> post-training emergence:** With `0%` synthetic CSP in both MaxText base pretraining and midtraining, `stage1_base` and `stage2_midtrain` solve `0.00%` across all 4 suites. Tunix SFT (`stage3_sft/best`, `val_loss=0.0169`) unlocks `60.94%` (4x4), `35.94%` (6x6), `75.00%` (9x9 easy), and `61.46%` (9x9 medium exact 1st move) with `0/264` truncations.
  - **Massive zero-shot transfer from 700 steps of fast Tunix GRPO:** Because JAX/Tunix KV-cached rollouts run ~4.5x faster (`~21s/step`), 700 GRPO steps on strictly non-Sudoku CSPs drove huge zero-shot Sudoku gains over `stage3_sft`: **`+20.31pp` on 4x4** (`60.94% -> 81.25%`, `100.0%` exact 1st move), **`+46.87pp` on 6x6** (`35.94% -> 82.81%`), **`+20.00pp` on 9x9 easy** (`75.00% -> 95.00%`), and **`+4.16pp` on 9x9 medium** (`61.46% -> 65.62%` exact 1st move).
  - **Outperforms Gemma 4 E2B-it on 9x9 easy play:** Our 268M from-scratch MaxText + Tunix model reaches **`95.00%` (`38/40`) on 9x9 easy** (`96.74%` valid moves) vs. Gemma 4 E2B-it's `93.75%` (`91.67%` valid moves), and also achieves a higher valid-move rate on 6x6 (`93.23%` vs. `91.81%`), while using **`4.6x-11.5x` fewer tokens per turn** (`115 / 133 / 163 / 183` vs. `528 / 1,019 / 1,230 / 2,107`).
  - **AdamW pretrain vs. sharded Muon (`gemma3-270m-sudoku` TorchTPU branch):** Using standard MaxText AdamW (instead of sharded Muon) produced higher Stage 2 base PPLs (`23.70 / 7.75 / 6.65 / 2.33` vs. `21.12 / 6.47 / 6.31 / 2.03`) and lower SFT-only 4x4/6x6 play, but Tunix's ~4.5x faster GRPO throughput enabled 3.9x more RL episodes within `< 20h`, pushing `9x9 easy` (`95.00%` vs. `92.50%`) and `9x9 medium` (`65.62%` vs. `64.58%`) above the TorchTPU run.

## Environment setup (`maxtext-tunix`)
Installed in an isolated conda environment on TPU `v5litepod-8` (`python=3.12`):
```bash
conda create -y -n maxtext-tunix python=3.12
uv pip install --python "$HOME/miniforge3/envs/maxtext-tunix/bin/python" \
  "maxtext[tpu]" "google-tunix" wandb matplotlib tpu-info datasets transformers sentencepiece
```
Verified versions: `jax==0.12.1`, `flax==0.12.12`, `maxtext==0.2.7`, `google-tunix==0.1.5`, `optax==0.2.9`, `orbax-checkpoint==0.12.13`, `grain==0.2.19`, `qwix==0.1.10`.

## Repository structure (`src/`)
- [gemma3_maxtext_cfg.py](src/gemma3_maxtext_cfg.py), [ckpt_bridge.py](src/ckpt_bridge.py) - MaxText Gemma 3 270M `pyconfig` builder and exact MaxText -> Tunix `flax.nnx` Orbax checkpoint bridge.
- [train_maxtext.py](src/train_maxtext.py) - Stages 1-2 native MaxText (`flax.nnx`) pretraining & midtraining trainer over `"sudoku"`-filtered `uint32` shards (`0%` CSP) with `tokamax.linear_softmax_cross_entropy_loss` (`mosaic_tpu`), AdamW, WSD cosine schedule, per-domain val PPL, and Orbax checkpointing.
- [train_tunix_sft.py](src/train_tunix_sft.py) - Stage 3 native Tunix `PeftTrainer` (`flax.nnx`) full-weight SFT with assistant-masked `tokamax.linear_softmax_cross_entropy_loss` (`mosaic_tpu`).
- [tunix_rollout.py](src/tunix_rollout.py), [train_tunix_grpo.py](src/train_tunix_grpo.py) - 8-chip data-parallel KV-cached JAX rollout engine (`jax.lax.fori_loop` inside `jax.jit`) and Stage 4 multi-turn non-Sudoku CSP GRPO RL trainer using Tunix `low_var_kl` and 16-chunk `shard_map` GRPO backward.
- [sudoku_eval_tunix.py](src/sudoku_eval_tunix.py), [eval_gemma4_notrunc.py](src/eval_gemma4_notrunc.py) - Strictly held-out 264-board 4-suite Sudoku evaluator supporting both MaxText and Tunix Orbax checkpoints with explicit truncation telemetry, plus the zero-truncation Gemma 4 E2B-it baseline script.
- [csp_envs.py](src/csp_envs.py), [prepare_data.py](src/prepare_data.py), [tokenizer_utils.py](src/tokenizer_utils.py) - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered data prep, and official `262,144`-vocab Gemma 3 tokenizer wrapper.
