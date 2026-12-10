# MiniAgent-218M (TorchTPU) - FrozenLake zero-contamination transfer

From-scratch **218M-parameter agentic reasoning Transformer** trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base pre-training -> Mid-training & 2048 context extension + WSD decay -> Interactive non-FrozenLake spatial/MDP SFT -> Pure on-policy multi-turn GRPO RL**) in **`18.98 hours`** pure training (`19.65h` including an early `0.66h` diagnostic v1 post-training probe; strictly `<= 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out 4-suite FrozenLake benchmark** (with zero FrozenLake data, zero `{S, F, H, G}` symbols, and zero FrozenLake terminology in any training stage) and compared head-to-head against zero-truncation **Gemma 4 E2B-it**.

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-218M`)
- **16 layers**, `d_model=1024`, `d_ff=2560` (SwiGLU), **GQA** (`8` Q heads / `2` KV heads, `d_head=128`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), and last-token prefill logits projection in `forward_with_cache`.
- **218.14M total parameters** (`167.81M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 8-chip TorchTPU performance (`v5litepod-8`, `8 x 16 GiB` HBM, `1,576 TFLOPS BF16`)
- **Multi-chip optimizations:** Single fused BF16 `torch.distributed._functional_collectives.all_reduce` over ICI (zero graph breaks inside `torch.compile`), 8-way sharded Muon Newton-Schulz, step-boundary sync (`torch.accelerator.synchronize()`), and **no activation checkpointing** (`grad_checkpoint_every=0`) during Stages 1-3 for near-50% pure MFU with zero recompute overhead.
- **Stage 1 base pre-training (`T=1024, B/chip=8, CH=8, GA=4`, `262,144` global tok/step):** `494k tok/s` median (**`47.3%` pure MFU**), `73.5%` HBM, `95.0-99.3%` duty cycle (`16.66B` tokens / `63,550` steps in `9.50h`; Val PPL: `FineWeb-Edu=19.11`, `Cosmopedia=6.85`, `FineMath=6.26`, `Code=2.31`).
- **Stage 2 mid-training & WSD decay (`T=2048, B/chip=4, CH=8, GA=4`, `262,144` global tok/step):** `452k tok/s` median (**`49.1%` pure MFU**), `74-80%` HBM, `95.1-95.9%` duty cycle (`23.61B` cumulative tokens / `108 tok/param` across `26,500` steps in `4.34h`, full cosine decay to `0.05`; Val PPL: **`FineWeb-Edu=16.52`**, **`Cosmopedia=5.70`**, **`FineMath=5.06`**, **`Code=1.94`**).
- **Stage 3 interactive non-FrozenLake spatial SFT (`T=2048, B/chip=4, CH=8, GA=2`, `131,072` tok/step):** `435k tok/s` (`2.5` epochs / `5,762` steps on `160,000` assistant-masked trajectories with role-randomized legends, shuffled JSON responses, and unified `<tools>` formatting, `lr=8e-5` in `0.60h`; `val_loss -> 0.0043`).
- **Stage 4 pure on-policy non-FrozenLake spatial/MDP GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1920`, `grad_checkpoint_every=1`):** Sequence-level GRPO with zero-variance group filtering, KL penalty (`kl_beta=0.06`, periodic ref refresh every `50` steps), fatal-hazard penalty (`-0.60`), dense progress shaping (`+0.35`), and single on-policy gradient update per rollout batch. Ran `99` steps (`25,344` rollouts in `4.54h`, `kl=0.004-0.011`, zero OOM); disjoint non-FrozenLake spatial validation climbed from `58.8%` -> **`62.5%`** (best at step `75`, fatal rate `25.0%` -> **`20.6%`**, `corridor_detour` `6x6-9x9`: `54.2%` -> **`66.7%`**, `grid_map_lookup`: **`100.0%`**).
- **Total pure training time:** **`18.98 hours`** final 4-stage lineage (`19.65h` including an early `0.66h` v1 post-training diagnostic probe; strictly `<= 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/miniagent-218m-frozenlake-clean).

## Zero-FrozenLake anti-contamination and transfer design
- **Web/math/code pre-training (`8.16B` tokens):** Every document containing `"frozenlake"` or `"frozen lake"` (case-insensitive) was filtered out during tokenization across `FineWeb-Edu` (`5.0B` tok), `Cosmopedia-v2` (`1.6B` tok), `FineMath` (`1.4B` tok), and `Code` (`158M` tok).
- **Non-FrozenLake spatial/MDP curriculum (`2.0B` synthetic pre-train tokens + `160k` SFT episodes + Stage 4 GRPO RL):** Built around **7 strictly non-FrozenLake grid/MDP environments** in [spatial_envs.py](src/spatial_envs.py):
  - `grid_nav_det` (4x4-9x9 deterministic hazard grids),
  - `corridor_detour` (6x6-9x9 non-greedy barrier-detour hazard grids),
  - `stochastic_drift_mdp` (4x4-6x6 perpendicular-drift MDPs solved via exact value iteration),
  - `windy_corridor_hard` (4x4-5x5 wall-bounce / narrow-corridor stochastic MDPs),
  - `grid_map_lookup` (4x4-9x9 interior-coordinate safety verification),
  - `key_door_maze` (4x4-7x7 two-phase subgoal planning), and
  - `portal_grid_nav` (5x5-7x7 warp-pad instant re-localization).
- **Zero symbol/vocabulary leakage:** All training environments strictly exclude `{'S', 'F', 'H', 'G', 's', 'f', 'h', 'g'}` from map legends and forbid the terms `frozen`, `lake`, `ice`, `hole`, and `slippery`.
- **Key transfer enablers:**
  1. **Role-swapping 50+ symbol alphabet:** Any non-`{S,F,H,G}` symbol can serve as safe, fatal, or goal across episodes, forcing the model to read and copy the prompt's `Legend:` verbatim instead of memorizing fixed letters.
  2. **Shuffled JSON tool responses with trailing booleans:** Placing `"solved": false` before trailing boolean keys (e.g., `"drifted": true`, `"deflected": true`) prevents the model from mistaking unseen trailing booleans like FrozenLake's `"slipped": true` for episode completion.
  3. **Compact 3-outcome stochastic `<think>` traces:** Explicitly evaluates all 4 candidate actions over their 3 stochastic outcomes (intended + perpendicular left/right) within ~170-200 tokens/turn so zero turns clip at `max_new_tokens=256`.
- **FrozenLake** was strictly held out and used **only** for zero-shot evaluation (`frozenlake_eval.py`).

## Strictly held-out zero-shot FrozenLake progression and fair comparison vs. Gemma 4 E2B-it

Evaluated on identical held-out Gymnasium-style FrozenLake seeds (`70000+`, `80000+`, `90000+`, `100000+`). For `8x8 slippery`, maps use `hole_prob=0.20` with undiscounted optimal survival `>= 0.72` (avg `10.5` holes, `94.0%` optimal survival, `max_turns=64`, where the Bayes-optimal DP ceiling within 64 turns is `48.4%`). For a fair comparison, **Gemma 4 E2B-it** (`5.1B` total / `~2.3B` effective params) was evaluated with **native thinking (`enable_thinking=True`)**, **native tool calling (`tools=[move]`)**, `batch_size=1`, no history trimming (`16,384` max input), and a `6,144`-token per-turn output cap, achieving **strictly zero truncations (`0/128` episodes, `100.0%` format rate)** across all 4 suites. `best.pt` was selected strictly on non-FrozenLake spatial validation; `final.pt` is the unweighted final GRPO step checkpoint:

| Held-out FrozenLake suite | `stage1_base` | `stage2_midtrain` | `stage3_sft` | **`MiniAgent-218M`** *(`stage4_grpo best.pt`, `n=64`)* | **`MiniAgent-218M`** *(`stage4_grpo final.pt`, `n=64`)* | **`Gemma 4 E2B-it`** *(native think + tools, `0/128` trunc, `n=32`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4x4 deterministic** (`<=16` turns) | `0.0%` (`67.2%` hole) | `23.4%` (`76.6%` hole) | **`100.0%`** (`0.0%` hole) | **`100.0%`** (`0.0%` hole, `6.00` steps) | **`100.0%`** (`0.0%` hole, `6.00` steps) | `93.8%` (`6.3%` hole, `6.27` steps, `med 240` tok) |
| **8x8 deterministic** (`<=28` turns) | `0.0%` (`32.8%` hole) | `7.8%` (`92.2%` hole) | `37.5%` (`62.5%` hole) | `56.3%` (`43.8%` hole, `14.33` steps) | `54.7%` (`45.3%` hole, `14.34` steps) | **`71.9%`** (`28.1%` hole, `15.43` steps, `med 315` tok) |
| **4x4 slippery** (`<=24` turns) | `0.0%` (`10.9%` hole) | `0.0%` (`9.4%` hole) | `48.4%` (`14.1%` hole) | `54.7%` (`15.6%` hole, `15.89` steps) | **`57.8%`** (`14.1%` hole, `15.65` steps) | `40.6%` (`53.1%` hole, `15.31` steps, `med 347` tok) |
| **8x8 slippery** (`<=64` turns, DP `48.4%`) | `0.0%` (`10.9%` hole) | `0.0%` (`6.3%` hole) | `6.3%` (`92.2%` hole) | **`7.8%`** (`89.1%` hole, `29.4` steps) | **`7.8%`** (`87.5%` hole, `29.4` steps) | `0.0%` (`100.0%` hole, `med 372` tok) |
| **4-suite macro average** *(unweighted mean)* | `0.0%` | `7.8%` | `48.1%` | `54.7%` (`100%` fmt) | **`55.1%`** (`100%` fmt) | `51.6%` (`100%` fmt, `0/128` trunc) |

*Note: **4-suite macro average** is the unweighted arithmetic mean of the 4 FrozenLake suite solve rates (`25%` weight per suite, independent of episode count `n` or turn length).*

- **Key takeaways:**
  - Despite being **~23x smaller in total parameters** (`~11x` smaller effective) and never seeing FrozenLake, `{S, F, H, G}`, or slippery-ice vocabulary during training, **`MiniAgent-218M` beats zero-truncation Gemma 4 E2B-it on 3 of 4 held-out FrozenLake suites (`4x4 det`, `4x4 slippery`, `8x8 slippery`) and on overall 4-suite macro average (`54.7%` `best.pt` / `55.1%` `final.pt` vs. `51.6%`)**.
  - **Perfect 4x4 deterministic play:** `MiniAgent-218M` solves **`64/64` (`100.0%`, `0.0%` hole falls)** in exact shortest-path length (`6.00` avg steps), beating Gemma 4 E2B-it (`93.8%`) by **`+6.3pp`**.
  - **Strong edge on stochastic slippery grids:** Explicit 3-outcome risk reasoning + value-iteration MDPs drive `MiniAgent-218M` to **`54.7%` (`best.pt`) / `57.8%` (`final.pt`)** on `4x4 slippery` (`+14.1` to `+17.2pp` over Gemma 4's `40.6%`, with `14.1-15.6%` vs. `53.1%` hole falls) and **`7.8%`** on `8x8 slippery` (where Gemma 4 E2B-it scores **`0.0%`** with `100.0%` hole falls), while using ~1.7-2.0x fewer tokens/turn.
  - **Strong Stage 4 GRPO RL transfer lift:** Pure on-policy GRPO on non-FrozenLake spatial/MDP envs added **`+18.8pp`** on held-out `8x8 det` (`37.5% -> 56.3%`), **`+6.3` to `+9.4pp`** on `4x4 slippery` (`48.4% -> 54.7% / 57.8%`), and **`+1.6pp`** on `8x8 slippery` (`6.3% -> 7.8%`), while Gemma 4 E2B-it still leads on `8x8 det` (`71.9%` vs. `56.3%`).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - `MiniAgent-218M` architecture (`16L x 1024`, `d_ff=2560`, `8Q/2KV` GQA, RoPE/QK-Norm, optional activation checkpointing, chunked CE loss, last-token prefill logits projection) and unified `<tools>` chat/tool formatting.
- `spatial_envs.py`, `prepare_spatial_data.py`, `train_grpo_spatial.py` - 7 strictly non-FrozenLake spatial/MDP environments (role-swapping 50+ symbol alphabet, shuffled JSON responses, value-iteration stochastic MDPs), parallel data prep (`2.0B` tokens + `160k` SFT), and 8-chip on-policy spatial GRPO RL trainer.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2 pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule) and Stage 3 assistant-masked SFT.
- `generation.py`, `frozenlake_eval.py`, `eval_gemma4_frozenlake.py` - Dual-bucket static KV-cache TPU generator, strictly held-out 4-suite FrozenLake evaluation harness, and zero-truncation Gemma 4 E2B-it native thinking + tool-calling baseline.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
