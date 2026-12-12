# Gemma 3 270M (random init, TorchTPU) - zero-Sudoku CSP transfer

From-scratch **randomly initialized Gemma 3 270M** (`268.10M` total / `100.33M` non-embedding parameters, official `262,144` SentencePiece vocabulary, strictly zero pretrained weights loaded) trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base pre-training -> Mid-training & 2048 context extension + WSD decay -> Interactive non-Sudoku CSP SFT -> Pure on-policy multi-turn GRPO RL**) in **`19.36 hours`** clean lineage (`19.84h` total wall-clock including a transient Stage 2 W&B `503` resume; strictly `< 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out Sudoku benchmark** (zero Sudoku data in any stage) and compared head-to-head against zero-truncation **Gemma 4 E2B-it** and the `main` **`MiniAgent-218M`** baseline.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`Gemma 3 270M`, randomly initialized)
- **Exact `Gemma3ForCausalLM` 270M architecture** (verified `0.00e+00` max abs logit diff vs. HuggingFace `Gemma3ForCausalLM` and exact parameter match `268,098,176` total / `100,326,016` non-embedding):
  - **18 layers**, `d_model=640`, `d_ff=2048` (**GeGLU** `gelu_pytorch_tanh`), **MQA** (`4` Q heads / `1` KV head, `head_dim=256`, `query_pre_attn_scalar=256`), `sqrt(640)` input embedding scaling, tied embeddings (`vocab_size=262,144`, native `<eos>=1`, `<start_of_turn>=105`, `<end_of_turn>=106`, single-token digits `0-9`).
  - **5:1 hybrid local/global attention**: 15 local sliding-window layers (`sliding_window=512`, `rope_local_base=10,000`) interleaved with 3 global full-attention layers (layers `5, 11, 17`, `rope_base=1,000,000`).
  - **4 `Gemma3RMSNorm`s per layer** (`input`, `post_attention`, `pre_feedforward`, `post_feedforward`, `(1.0 + weight)` formulation initialized to zeros) + **QK-Norm** (`q_norm`, `k_norm` of dim `256`).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 8-chip TorchTPU optimizations for 262k vocabulary (`v5litepod-8`, `8 x 16 GiB` HBM)
- **Single-chunk compiled CE & GRPO kernels (`ce_one_chunk_fwd_bwd`, `grpo_one_chunk_fwd_bwd`, `ce_one_chunk_eval`, `lp_one_chunk`):** Compiling ONE `[N_c, 262144]` chunk indexed by pre-allocated static TPU scalar tensors `c_idx` and looping in Python guarantees XLA never overlaps multiple `[N_c, 262144]` FP32 logit buffers in HBM and donates `tok_emb.weight.grad` in-place - delivering a **7.2x speedup** (`46.5k -> 334.1k tok/s`, `98.6%` duty cycle) and **`3.6 GiB` lower HBM** (`14.34 -> 10.75 GiB`) vs. unrolled multi-chunk graphs on `16 GiB` TPU v5e chips.
- **Stage 1 base pre-training (`T=1024, B/chip=8, CH=8, GA=4, CKPT=0`, `262,144` tok/step):** `328k tok/s` (`36.3%` pure MFU, `88-98%` duty cycle; `11.10B` tokens in `9.51h`; Val PPL: `FineWeb-Edu=24.40`, `Cosmopedia=8.24`, `FineMath=8.04`, `Code=2.84`, `Synthetic CSP=1.12`).
- **Stage 2 mid-training & 2048 context extension + WSD decay (`T=2048, B/chip=4, CH=4, GA=4, CKPT=0`, `262,144` tok/step):** `18,500` steps (`15.95B` cumulative tokens / `159 tok/non-emb param`, full cosine decay to `0.05` in `4.64h` clean lineage / `5.13h` incl. W&B `503` resume; Val PPL: **`FineWeb-Edu=21.12`**, **`Cosmopedia=6.93`**, **`FineMath=6.49`**, **`Code=2.06`**, **`Synthetic CSP=1.08`**).
- **Stage 3 interactive non-Sudoku CSP SFT (`T=2048, B/chip=4, CH=4, GA=2, CKPT=0`, `131,072` tok/step):** `1.80` epochs (`3,150` steps / `412.9M` tokens on `112,362` assistant-masked trajectories, `lr=5e-5` in `0.71h`; `val_loss -> 0.0197`).
- **Stage 4 pure on-policy non-Sudoku CSP GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1792`, `P=1536, G=256`, `train_B=4, lp_chunks=7`, `grad_checkpoint_every=1`):** `157` steps (`40,192` interactive rollouts in `4.50h`, `lr=5e-6`, `kl_beta=0.06`, ref refresh every `50` steps); disjoint non-Sudoku CSP validation solve rate climbed from `69.4%` -> **`80.6%`** at `best.pt` (step `120`; `grid_set_ops`: `40.6% -> 90.6%`, `grid_set_ops_sparse`: `34.4% -> 40.6%`, `minesweeper`: `91.7% -> 100.0%`, `skyscrapers`: `91.7% -> 100.0%`).
- **Total pure training time:** **`19.36 hours` clean lineage** (`19.84 hours` total wall-clock incl. Stage 2 W&B `503` retry; strictly `< 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/gemma3-270m-sudoku-scratch).

## Zero-Sudoku anti-contamination design
- **Web/math/code pre-training (`4.35B` unique Gemma-3 `uint32` tokens):** Every document containing `"sudoku"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu` (`2.5B` tok), `Cosmopedia-v2` (`900M` tok), `FineMath` (`800M` tok), and `Code` (`153.5M` tok), dropping `3,406` documents.
- **Non-Sudoku CSP curriculum (`1.60B` synthetic traces + `112.4k` SFT seqs + Stage 4 RL):** Built around **7 strictly non-Sudoku constraint-satisfaction & grid-deduction environments** in [csp_envs.py](src/csp_envs.py): `grid_set_ops`, `grid_set_ops_sparse`, `futoshiki`, `kenken`, `graph_coloring`, `skyscrapers`, and `minesweeper`.
- **Sudoku** was strictly held out and used **only** for zero-shot evaluation (`sudoku_eval.py`).

## Strictly held-out zero-shot Sudoku progression and fair comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Sudoku boards and seeds (`10000`, `20000`, `30000`, `40000`). Both **Gemma 3 270M (random init)** (`<=512` tok/turn, `0/264` truncations) and **Gemma 4 E2B-it** (`5.1B` total / `E2B` effective params, native `enable_thinking=True`, native `tools=[place]`, `8,192` in / `16,384` out, `0/80` truncations) achieved **strictly zero truncations and `100.0%` format compliance**:

| Held-out Sudoku suite | `stage1_base` | `stage2_midtrain` | `stage3_sft` | **`Gemma 3 270M (random init)`** *(`stage4_grpo` best, full `264` / matched `80`)* | `MiniAgent-218M` *(`main`, full `264`)* | **`Gemma 4 E2B-it`** *(native think+tools, `<=16384` tok, `0/80` trunc)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4x4 full play** (`7` blanks) | `81.25%` | `93.75%` | `96.88%` | `93.75%` / **`100.0%`** (`95.7%` / `100.0%` valid, `med 95` tok) | `96.9%` | **`100.0%`** (`96.6%` valid, `med 528` tok, `0/16` trunc) |
| **6x6 full play** (`10` blanks) | `90.62%` | `76.56%` | `32.81%` | `84.38%` / `75.00%` (`92.9%` / `89.3%` valid, `med 151` tok) | **`93.8%`** | **`93.8%`** (`91.8%` valid, `med 1,019` tok, `0/16` trunc) |
| **9x9 easy full play** (`10` blanks) | `97.50%` | **`100.0%`** | `60.00%` | **`97.50%`** / **`100.0%`** (`99.0%` / `100.0%` valid, `med 163` tok) | `95.0%` | `93.8%` (`91.7%` valid, `med 1,230` tok, `0/16` trunc) |
| **9x9 medium deduce** (`36` blanks) | `57.29%` | `59.38%` | `67.71%` | **`82.29%`** / **`81.25%`** (`89.6%` / `90.6%` valid, `med 186` tok) | `66.7%` | **`96.9%`** (`100.0%` valid, `med 2,107` tok, `0/32` trunc) |

- **Key takeaways:**
  - **Massive `+15.6pp` leap on 36-blank 9x9 medium deduction over `MiniAgent-218M` (`82.29%` vs. `66.7%`)** despite having **1.67x fewer non-embedding parameters** (`100.3M` vs. `167.8M`) and training on fewer tokens (`15.95B` vs. `23.59B`) - closing over half the gap to 5.1B **Gemma 4 E2B-it** (`96.9%`) while using **11.3x fewer tokens per turn** (`med 186` vs. `2,107`).
  - **Beats Gemma 4 E2B-it on 9x9 easy full play**: **`97.50%`** (`39/40`, `99.0%` valid) on the full suite and **`100.0%`** (`16/16`, `100.0%` valid, zero invalid moves) on the exact matched 16 boards vs. Gemma 4 E2B-it's `93.75%` (`91.7%` valid), using **7.5x fewer tokens/turn** (`med 163` vs. `1,230`).
  - **Ties Gemma 4 E2B-it at `100.0%` (`16/16`) on the matched 4x4 boards** with `100.0%` valid-move rate (`+3.4pp` higher than Gemma 4 E2B-it's `96.6%`) and **5.6x fewer tokens/turn** (`med 95` vs. `528`).
  - **Gemma 3 270M architecture advantages for grid deduction**: single-digit tokenization (`0-9` are always separate tokens), deep 18-layer stack with 4 RMSNorms/layer + QK-Norm, and wide `head_dim=256` attention heads already pushed **`stage1_base` alone** to `81.3% / 90.6% / 97.5% / 57.3%` (compared to `MiniAgent-218M`'s `stage1_base` `37.5% / 0.0% / 0.0% / 54.2%`).
  - **Stage 4 on-policy GRPO RL** again delivered large zero-shot lifts over SFT: **`+51.6pp`** on 6x6 (`32.8% -> 84.4%`), **`+37.5pp`** on 9x9 Easy (`60.0% -> 97.5%`), and **`+14.6pp`** on 9x9 Medium (`67.7% -> 82.3%`).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - Exact randomly-initialized `Gemma 3 270M` architecture (`18L x 640`, `d_ff=2048` GeGLU, `4Q/1KV` MQA `head_dim=256`, `5:1` local `sliding_window=512` / global attention, dual RoPE `10k`/`1M`, 4 `Gemma3RMSNorm`s + QK-Norm, `sqrt(640)` embed scale), single-chunk compiled CE/GRPO kernels, and official `262,144`-vocab Gemma 3 tokenizer wrapper.
- `csp_envs.py`, `prepare_data.py`, `train_grpo_csp.py` - 7 strictly non-Sudoku CSP/grid-deduction environments, `"sudoku"`-filtered `uint32` web/CSP/SFT data prep, and 8-chip on-policy CSP GRPO RL trainer with 1-chunk compiled GRPO backward.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule, 1-chunk compiled CE) and Stage 3 assistant-masked SFT.
- `generation.py`, `sudoku_eval.py`, `eval_gemma4_notrunc.py` - Dual-bucket static KV-cache TPU generator supporting Gemma 3 hybrid sliding/global masks, strictly held-out 4-suite Sudoku evaluation harness with explicit truncation telemetry, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
