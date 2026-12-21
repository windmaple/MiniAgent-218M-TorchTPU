# Gemma 3 270M (MaxText + Tunix, random init, 0% CSP in pretrain & midtrain) - 5-stage Sudoku training

From-scratch **randomly initialized Gemma 3 270M** (`268,098,176` total / `100,326,016` non-embedding parameters, official `262,144` SentencePiece vocabulary from `google/gemma-3-270m-it`, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** in **JAX (`flax.nnx` only)** using **MaxText** (`0.2.7`) for pretraining & midtraining and **Tunix** (`0.1.8`) for SFT & GRPO RL across a 5-stage pipeline (**Stage 1 MaxText base pretraining with 0% CSP -> Stage 2 MaxText midtraining & 2048 context extension + WSD decay with 0% CSP -> Stage 3 Tunix non-Sudoku CSP SFT -> Stage 4 Tunix non-Sudoku CSP GRPO RL -> Stage 5 Tunix Sudoku-specific GRPO RL**) in **`19.78 hours`** pure training time (strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated across all 5 stage checkpoints on the **strictly held-out 264-board Sudoku benchmark** (`2/168` play truncations / `12/264` total in Stage 5) and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture and JAX/flax.nnx stack
- **Exact Gemma 3 270M architecture (randomly initialized, `flax.nnx`):**
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (`5, 11, 17`, `rope_base=1,000,000`).
  - **4 RMSNorms per layer** (`pre_attention`, `post_attention`, `pre_ffw`, `post_ffw`) + **QK-Norm** (`head_dim=256`).
- **MaxText -> HF `safetensors` -> Tunix handoff (zero custom bridge):**
  - Stages 1-2 instantiate MaxText's native `flax.nnx` Gemma 3 model (`model_name=gemma3-4b`, `override_model_config=true` with exact 270M overrides) and export the final checkpoint directly to standard HuggingFace `model.safetensors` + `config.json` (`236` text-only `Gemma3ForCausalLM` tensors, `512 MB` BF16) using MaxText's built-in `GEMMA3_MAXTEXT_TO_HF_PARAM_MAPPING` and `GEMMA3_MAXTEXT_TO_HF_PARAM_HOOK_FN`.
  - Stages 3-5 load that standard HF `model.safetensors` directly into Tunix `Gemma3(ModelConfig.gemma3_270m())` (`flax.nnx`) via Tunix's built-in `tunix.models.gemma3.params_safetensors.create_model_from_safe_tensors`.
- **Simple, student-friendly stack:** Pure 8-chip data parallelism (`ici_data_parallelism=8` in MaxText, `jax.make_mesh((8, 1), ("fsdp", "tp"))` in Tunix), **Grain** (`grain.MapDataset`) dataloading, built-in `transformers.AutoTokenizer`, plain unchunked Optax/Tunix losses (no `custom_vjp`, `shard_map`, `lax.scan` chunking, or `jax.device_put`), Tunix native `VanillaRollout` / `Sampler` / `Gemma4`, and native **AdamW** across all 5 stages.

## 5-stage pipeline (19.78 hours pure training on `v5litepod-8`)
- **Plain unchunked Optax CE + Grain (no custom kernels or chunking):** Both [train_maxtext.py](src/train_maxtext.py) and [train_tunix_sft.py](src/train_tunix_sft.py) compute plain `optax.softmax_cross_entropy_with_integer_labels(logits, y)` directly over each micro-batch with gradient accumulation (`optax.MultiSteps` in MaxText, `TrainingConfig.gradient_accumulation_steps` in Tunix `PeftTrainer`), utilizing **`~98%` HBM** (`15.49-15.52 / 15.75 GiB`) with simple, readable code.
- **Stage 1 MaxText base pretraining (`0%` synthetic CSP, `13,700` steps, `7.1827B` tokens in `7.53h`):** Trained strictly on `"sudoku"`-filtered natural web, encyclopedic, math, and code corpora (`fineweb_edu=0.52`, `cosmopedia=0.19`, `finemath=0.22`, `code=0.07`; `T=1024`, `B_dev=4`, `GA=16`, `524,288` tok/step, AdamW `lr=1.4e-3` WSD stable, `265.8k tok/s`, `29.4%` MFU). Final Val PPL: `FineWeb-Edu=25.86`, `Cosmopedia=9.55`, `FineMath=8.76`, `Code=2.74`. Held-out Sudoku score: **`0.00%`** (`264/264` truncations).
- **Stage 2 MaxText midtraining & 2048 context extension + WSD cosine decay (`0%` synthetic CSP, `8,100` steps, `11.4295B` cumulative tokens in `4.51h`):** Context extended to `T=2048` (`B_dev=2`, `GA=16`, `524,288` tok/step) on up-weighted math/encyclopedic/code data (`fineweb_edu=0.30`, `cosmopedia=0.24`, `finemath=0.34`, `code=0.12`) with WSD cosine LR decay (`8.0e-4 -> 4.0e-5`, `262.2k tok/s`, `29.6%` MFU). Final Val PPL: **`FineWeb-Edu=23.07`**, **`Cosmopedia=7.77`**, **`FineMath=7.11`**, **`Code=2.26`**. Exported directly to `model.safetensors`. Held-out Sudoku score: **`0.00%`** (`244/264` truncations).
- **Stage 3 Tunix `PeftTrainer` full-weight non-Sudoku CSP SFT (`5.5` epochs, `9,652` steps in `1.92h` / `115.18m`):** Loaded directly from Stage 2 `model.safetensors` via `params_safetensors.create_model_from_safe_tensors`; assistant-masked trajectory tuning via native `PeftTrainer.train(train_ds, eval_ds)` with Grain (`T=2048`, `B_dev=4`, `GA=2`, `131,072` tok/step, AdamW `lr=2.5e-4`, `wd=0.02`, `15.49/15.75 GiB` HBM) on the exact same `112,362` packed `2048`-token trajectories across the 7 non-Sudoku CSPs.
- **Stage 4 Tunix on-policy non-Sudoku CSP GRPO RL (`494` steps, `31,616` episodes in `4.81h` / `288.5m`):**
  - Uses Tunix native `VanillaRollout` (single `rollout.generate(...)` call per turn, `prompts_per_step=8`, `group_size=8` -> `64` rollouts/step), Grain batching, and plain unchunked GRPO loss with `rl_common.selective_log_softmax` + `rl_common.compute_kl_divergence(..., method="low_var_kl")`.
  - Anchored to frozen `stage3_sft/best` (`kl_beta=0.08`, `lr=3.0e-6`). Disjoint 64-ep non-Sudoku CSP val reached **`62.5%`** (`val_mean_r: 0.739 -> 0.785`, best at step `380`), lifting zero-shot held-out Sudoku to `32.81%` (4x4), `9.38%` (6x6), `5.00%` (9x9 easy), and **`45.83%`** (9x9 medium exact 1st move).
- **Stage 5 Tunix Sudoku-specific GRPO RL (`105` steps, `6,720` episodes in `1.01h` / `60.4m`):**
  - Launched via `train_tunix_grpo.py --env_mode sudoku` from `stage4_grpo/best` (KL-anchored to `stage4_grpo/best`, `kl_beta=0.06`, `lr=3.0e-6`, `64` rollouts/step).
  - Trains on seeds `500,000,000-590,000,000` and selects `best` on `64` disjoint Sudoku val boards (`600,000,000+`), explicitly hashing and rejecting any board matching the 264 held-out eval boards (`seeds 10000..40095`).
  - Disjoint 64-board Sudoku validation climbed monotonically from **`15.6%` -> `64.1%`** (`val_r: 0.137 -> 0.859`, `best == final` at step `105`: `4x4: 25% -> 93.8%`, `6x6: 12.5% -> 81.2%`, `9x9_easy: 0% -> 50.0%`, `9x9_med: 25% -> 31.2%`, `kl=0.0461`).
- **Total pure training time:** `7.528h + 4.513h + 1.920h + 4.808h + 1.007h =` **`19.78 hours`** (`< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-maxtext-tunix) (group `gemma3-270m-maxtext-tunix-final-v5e8`).

## Anti-contamination design
- **Stages 1-2 pretraining & midtraining (`11.43B` tokens, `0%` CSP):** Uses the exact same `"sudoku"`-filtered `uint32` shards as MiniAgent (`FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, `Code`; `3,406` documents dropped, `0%` synthetic CSP data in both Stage 1 and Stage 2).
- **Stages 3-4 zero-Sudoku CSP post-training:** Built strictly around **7 non-Sudoku constraint-satisfaction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Stage 5 Sudoku-specific RL:** Samples fresh boards from disjoint seed ranges (`500M-590M` train, `600M+` val) and explicitly checks every initial board tuple against all 264 held-out eval boards (`seeds 10000..40095`), guaranteeing `0/264` overlap with the evaluation suite ([sudoku_eval_tunix.py](src/sudoku_eval_tunix.py)).

## Stage 3 SFT dataset and thinking traces
- **Size & packing:** `120,000` training episodes + `2,000` disjoint validation episodes (`8,000,000+` val seed range) generated by [prepare_data.py](src/prepare_data.py) from [csp_envs.py](src/csp_envs.py), packed into `112,362` train / `2,349` val sequences at `seq_len=2048` (`230.12M` tokens/epoch, `25.78%` assistant-only supervised token ratio, `-100` loss masking elsewhere).
- **7-family non-Sudoku CSP mixture:** `grid_set_ops` (`26%`), `grid_set_ops_sparse` (`26%`), `futoshiki` (`14%`), `kenken` (`14%`), `graph_coloring` (`8%`), `skyscrapers` (`6%`), and `minesweeper` (`6%`) - strictly zero Sudoku puzzles.
- **Programmatic thinking traces & error recovery:** Every assistant turn includes a concise, deterministic solver-derived `<think>...</think>` trace (listing row/column/group eliminations, candidate sets, or constraint checks; not distilled from another LLM) immediately preceding `<tool_call>` (`place`, `assign`, or `mark`). `22%` of episodes inject a deliberate constraint-violating move and `<tool_response>` error followed by a self-correction `<think>` turn.

## Strictly held-out 264-board Sudoku progression and comparison vs. Gemma 4 E2B-it

Evaluated across all 5 training stage checkpoints on the complete **264-board held-out Sudoku suite** (`prefill_len=1536`, `max_new_tokens=512`, greedy `T=0`, **`0/128` 4x4+6x6 truncations / `12/264` total in Stage 5**) alongside zero-truncation **Gemma 4 E2B-it** (`enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `80` boards, `0/80` truncations):

| Held-out Sudoku suite | `stage1_base` *(0% CSP)* | `stage2_midtrain` *(0% CSP)* | `stage3_sft` *(non-Sudoku)* | `stage4_grpo` *(non-Sudoku)* | **`stage5_grpo_sudoku/best`** *(264 boards)* | **`Gemma 4 E2B-it`** *(80 boards, `<=16,384` tok)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `0.00%` (`64/64` trunc) | `0.00%` (`64/64` trunc) | `6.25%` (`95.3%` 1st, `3/64` trunc) | `32.81%` (`62.1%` valid, `3/64` trunc) | **`95.31%`** (`95.63%` valid, `med 117` tok, **`0/64` trunc**) | **`100.0%`** (`96.55%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `0.00%` (`64/64` trunc) | `0.00%` (`44/64` trunc) | `3.12%` (`90.6%` 1st, `0/64` trunc) | `9.38%` (`53.3%` valid, `1/64` trunc) | **`85.94%`** (`92.38%` valid, `med 135` tok, **`0/64` trunc**) | **`93.75%`** (`91.81%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `0.00%` (`40/40` trunc) | `0.00%` (`40/40` trunc) | `0.00%` (`90.0%` 1st, `2/40` trunc) | `5.00%` (`49.2%` valid, `0/40` trunc) | **`35.00%`** (`68.28%` valid, `med 162` tok, `2/40` trunc) | **`93.75%`** (`91.67%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks, exact 1st move) | `0.00%` (`96/96` trunc) | `0.00%` (`96/96` trunc) | `34.38%` (`57.3%` valid, `14/96` trunc) | `45.83%` (`75.9%` valid, `13/96` trunc) | **`54.17%`** (`81.40%` valid, `med 137` tok, `10/96` trunc) | **`96.88%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Clean 0% CSP -> zero-shot transfer -> Stage 5 Sudoku specialization:** Stages 1-2 (`0%` CSP, `11.43B` tokens) score `0.00%`; non-Sudoku SFT + GRPO (Stages 3-4) unlock zero-shot Sudoku reasoning (`95.3%` exact 1st move on 4x4 & 6x6, `45.83%` on 9x9 medium); and **1 hour (`105` steps) of Stage 5 Sudoku-specific GRPO** jumps every suite sharply: **`+62.50pp` on 4x4** (`32.81% -> 95.31%`), **`+76.56pp` on 6x6** (`9.38% -> 85.94%`), **`+30.00pp` on 9x9 easy** (`5.00% -> 35.00%`), and **`+8.34pp` on 9x9 medium** (`45.83% -> 54.17%`).
  - **Strong 4x4 & 6x6 play at 4.5x-15.4x fewer tokens/turn than Gemma 4 E2B-it:** Stage 5 reaches **`95.31%` on 4x4** (`100.0%` exact 1st move, `0/64` trunc) and **`85.94%` on 6x6** (`100.0%` exact 1st move, `0/64` trunc) with median turn lengths of **`117 / 135 / 162 / 137`** vs. **`528 / 1,019 / 1,230 / 2,107`** tokens/turn.
  - **Simplicity vs. compute tradeoff:** Removing all loss/rollout chunking, `custom_vjp`, `shard_map`, and custom rollout engines keeps the entire `src/` cleanly readable for teaching while staying within the same `< 20h` TPU budget (`11.43B` pretrain tokens, `5.5` SFT epochs, `64` rollouts/step GRPO; note that smaller `B=64` GRPO introduces higher seed variance on 9x9 easy across runs, ranging from `35.0%` to `77.5%`).

## Environment setup (`maxtext-tunix`)
Installed in an isolated conda environment on TPU `v5litepod-8` (`python=3.12`):
```bash
conda create -y -n maxtext-tunix python=3.12
uv pip install --python "$HOME/miniforge3/envs/maxtext-tunix/bin/python" \
  "maxtext[tpu]" "google-tunix>=0.1.8" wandb matplotlib tpu-info datasets transformers sentencepiece sqlalchemy
# Authenticate with Hugging Face for gated official repos (`google/gemma-3-270m-it`, `google/gemma-4-E2B-it`)
hf auth login
```
Verified versions: `jax==0.12.1`, `flax==0.12.12`, `maxtext==0.2.7`, `google-tunix==0.1.8`, `optax==0.2.9`, `orbax-checkpoint==0.12.13`, `grain==0.2.19`, `qwix==0.1.10`.

## Repository structure (`src/`)
The codebase is intentionally kept minimal and student-friendly: simple 8-chip data parallelism (no complex sharding or `jax.device_put`), **Grain** dataloaders, plain unchunked Optax/Tunix losses (no `custom_vjp`, `shard_map`, or chunked/fused CE ops), built-in HuggingFace `AutoTokenizer` (shared across MaxText and Tunix), and Tunix native `VanillaRollout` / `Sampler` / `Gemma4`:

- [gemma3_maxtext_cfg.py](src/gemma3_maxtext_cfg.py), [train_maxtext.py](src/train_maxtext.py) - MaxText Gemma 3 270M `pyconfig` builder and Stages 1-2 native MaxText (`flax.nnx`) pretraining & midtraining over `"sudoku"`-filtered `uint32` shards (`0%` CSP) using Grain (`grain.MapDataset.mix`), simple 8-chip data parallelism, plain `optax.softmax_cross_entropy_with_integer_labels`, AdamW + WSD cosine schedule, and built-in HuggingFace `model.safetensors` export.
- [train_tunix_sft.py](src/train_tunix_sft.py) - Stage 3 native Tunix `PeftTrainer.train()` (`flax.nnx`) full-weight SFT with Grain `MapDataset` and plain assistant-masked Optax CE loss.
- [train_tunix_grpo.py](src/train_tunix_grpo.py) - Stages 4-5 multi-turn GRPO RL trainer (`--env_mode csp` for Stage 4 non-Sudoku CSPs, `--env_mode sudoku` for Stage 5 disjoint Sudoku RL) using Tunix native `VanillaRollout`, Grain batching, and plain unchunked `selective_log_softmax` + `compute_kl_divergence(..., method="low_var_kl")`.
- [sudoku_eval_tunix.py](src/sudoku_eval_tunix.py), [eval_gemma4_notrunc.py](src/eval_gemma4_notrunc.py) - Strictly held-out 264-board 4-suite Sudoku evaluator using Tunix native `VanillaRollout`, plus the zero-truncation Gemma 4 E2B-it baseline using Tunix's built-in `tunix.models.gemma4` + `tunix.generate.sampler.Sampler` (pure JAX/Tunix, no TorchTPU).
- [infer_vllm.py](src/infer_vllm.py) - Offline batched multi-turn Sudoku inference for the final Stage 5 HuggingFace `safetensors` checkpoint using **vLLM** (`vllm-tpu` on TPU or `vllm` on GPU).
- [csp_envs.py](src/csp_envs.py), [prepare_data.py](src/prepare_data.py), [tokenizer_utils.py](src/tokenizer_utils.py) - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered data prep, and thin chat/tool-call helpers around built-in `transformers.AutoTokenizer`.

## Inference with vLLM
Stage 5 exports the final checkpoint (`checkpoints/stage5_grpo_sudoku/best`) to standard HuggingFace `model.safetensors` + `config.json` + tokenizer files via Tunix's built-in `params_safetensors.export_to_hf_state_dict`. Verified live on TPU v5e with `vllm-tpu==0.35.0` (`tp_size=1`, `8/8 = 100.0%` on 4x4 play at `1,507 tok/s`):

```bash
# Install vLLM for TPU (in a separate env)
conda create -y -n vllm-tpu python=3.12
uv pip install --python "$HOME/miniforge3/envs/vllm-tpu/bin/python" vllm-tpu

# Run inference on the final Stage 5 checkpoint
python src/infer_vllm.py --suite 4x4 --num_puzzles 8 --verbose
python src/infer_vllm.py --suite all --num_puzzles 0
```
