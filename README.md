# MiniAgent-218M (TorchTPU) - Wordle transfer

From-scratch **218M-parameter agentic reasoning Transformer** trained end-to-end on an **8-chip Cloud TPU `v5litepod-8`** using **TorchTPU** (`torch_tpu==0.3.0`) across a 4-stage pipeline (**Base pre-training -> Mid-training & 2048 context extension + WSD decay -> Interactive non-Wordle lexical SFT -> Pure on-policy multi-turn GRPO RL**) in **`17.81 hours`** clean-lineage pure training (`18.48h` total compute including an aborted `0.67h` Stage 3/4 v1 pass; strictly `<= 20.0h` budget, excluding data prep and evaluation). Evaluated zero-shot on a **strictly held-out Wordle benchmark** (with zero Wordle data, zero `GREEN`/`YELLOW`/`GRAY` labels, and zero target overlap in any training stage).

![Training and evaluation summary](assets/training_and_eval_summary.png)

## Architecture (`MiniAgent-218M`)
- **16 layers**, `d_model=1024`, `d_ff=2560` (SwiGLU), **GQA** (`8` Q heads / `2` KV heads, `d_head=128`), RMSNorm + QK-Norm, RoPE (`theta=100000`, `max_seq_len=2048`), tied embeddings (`vocab_size=49,152` SmolLM2 BPE with `<|im_start|>`, `<|im_end|>`, `<think>`, `<tool_call>`, `<tool_response>`), and last-token prefill logits projection in `forward_with_cache`.
- **218.14M total parameters** (`167.81M` non-embedding).
- **Optimizers:** **8-way sharded Hybrid Muon** (each TPU chip orthogonalizes `1/8` of the 2D hidden matrices via Newton-Schulz and sums updates with a fused `funcol.all_reduce`) + **AdamW** for pre-training/mid-training; AdamW for SFT and GRPO RL.

## 8-chip TorchTPU performance and HBM maximization (`v5litepod-8`, `8 x 15.75 GiB` HBM, `1,576 TFLOPS BF16`)
- **Zero-recompute, graph-break-free chunked cross-entropy (`chunked_ce_loss_and_grads`):** Standard chunked CE kept all `[N, 49152]` fp32 logits live across chunks (`3.2-6.4 GiB` HBM), capping batch size at `B/chip=8` (`T=1024`) / `B/chip=4` (`T=2048`). Splitting `torch.compile(model.forward_hidden)` from a compiled `@torch.no_grad()` analytical `chunked_ce_loss_and_grads` kernel (accumulating `dW` directly into `output_weight.grad` and calling `h.backward(dh)`) cuts LM-head HBM by `~16x` with **0% recomputation**, **0 Dynamo graph breaks**, and exact bf16 gradient parity.
- **CPU batch prefetching & multi-chip optimizations:** Overlaps `DomainShardLoader.next_batch()` with TPU execution before step-boundary `torch.accelerator.synchronize()`, alongside single fused BF16 `funcol.all_reduce`, 8-way sharded Muon Newton-Schulz, and **zero activation checkpointing** (`grad_checkpoint_every=0`) across Stages 1-3.
- **Stage 1 base pre-training (`T=1024, B/chip=14, CH=7, GA=2`, `229,376` global tok/step):** `534.6k tok/s` median (`543.4k` max, **`51.2%` median / `52.1%` peak pure MFU**, up from `47.0%`), **`91.9%` peak HBM** (`81.6%` median), **`96.0%` median / `99.5%` peak duty cycle** (`18.08B` tokens in `9.51h`; Val PPL: `FineWeb-Edu=19.40`, `Cosmopedia=6.98`, `FineMath=6.89`, `Code=2.72`, `Synthetic Lexical=1.06`).
- **Stage 2 mid-training & WSD decay (`T=2048, B/chip=7, CH=7, GA=2`, `229,376` global tok/step):** `489.1k tok/s` median (`493.7k` max, **`53.1%` median / `53.6%` peak pure MFU**, up from `48.2%`), **`94.9%` peak HBM** (`86.4%` median), **`96.3%` median / `99.7%` peak duty cycle** (`25.64B` cumulative tokens in `4.37h`, full cosine decay to `0.05`; Val PPL: **`FineWeb-Edu=16.77`**, **`Cosmopedia=5.73`**, **`FineMath=5.56`**, **`Code=2.10`**, **`Synthetic Lexical=1.05`**).
- **Stage 2b open-vocabulary tag refresh (`T=2048, B/chip=7, CH=7, GA=2`, `5,600` steps):** `486.9k tok/s` median (**`52.9%` median / `53.5%` peak MFU**), **`95.0%` peak HBM**, **`96.8%` median / `99.8%` peak duty cycle** (`26.93B` cumulative tokens / `123 tok/param` in `0.75h`; Val PPL: `FineWeb-Edu=16.88`, `Cosmopedia=5.77`, `FineMath=5.59`, `Code=2.08`, `Synthetic Lexical=1.06`).
- **Stage 3 interactive non-Wordle lexical SFT (`T=2048, B/chip=7, CH=7, GA=1`, `114,688` tok/step):** `461.8k tok/s` median (`466.5k` max), **`91.8%` median / `98.4%` peak HBM**, **`99.4%` median / `99.7%` peak duty cycle** (`2.5` epochs on `180,000` assistant-masked non-Wordle trajectories, `lr=8e-5` in `0.34h` / `20.2 min`; `val_loss -> 0.0185` best).
- **Stage 4 pure on-policy non-Wordle lexical GRPO RL (`256` parallel multi-turn rollouts/step, `32/chip`, `T=1920`, `grad_checkpoint_every=1`):** Sequence-level GRPO with zero-variance group filtering, KL penalty (`kl_beta=0.06`, periodic ref refresh every `50` steps), and single on-policy gradient update per rollout batch. All `200` steps (`51,200` rollouts in `2.86h`, `~46-52s/step`); disjoint non-Wordle validation solve rate peaked at step `30` (`best.pt`: `82.7%` -> **`85.7%`**, `lexical_constraint_search`: `81.2%` -> **`93.8%`**).
- **Total pure training time:** **`17.81 hours`** clean lineage (`18.48h` total compute including the superseded `0.67h` v1 Stage 3/4 pass, strictly `<= 20.0h`), tracked on [Weights & Biases](https://forge.coreweave.com/wandb/windmaple/miniagent-218m-wordle-clean).

## Zero-Wordle anti-contamination design
- **Web/math/code pre-training (`8.16B` tokens):** Filtered out documents mentioning `"wordle"` (alongside `"sudoku"` and `"frozenlake"`) across `FineWeb-Edu`, `Cosmopedia-v2`, `FineMath`, and `Code`.
- **Strictly disjoint word lists ([word_lists.py](src/word_lists.py)):** All `300` held-out `wordle_eval_targets` plus banned labels (`WORDLE`, `GREEN`, `YELLOW`, `GRAY`, `GREY`) are strictly excluded from every training environment.
- **7 strictly non-Wordle lexical & deductive environments ([lexical_envs.py](src/lexical_envs.py)):**
  - `slot_feedback_deduce_467` - multi-turn positional-feedback word deduction on **4-, 6-, and 7-letter English words only** (never 5-letter Wordle), using **350k+ combinatorial non-Wordle feedback tag triplets** (52 non-Wordle colors + 71 status tags) so the model must copy unseen feedback tags verbatim from the rules.
  - `clue_ledger_filter` - midgame 2-clue ledger synthesis (`80%` 4/6/7-letter English words, `20%` non-word codes).
  - `mastermind_code_5` - multi-length (`4/5/6/7`-slot) non-word digit/symbol code-breaking with dedicated `*_code`/`try_pin` tools (never `guess(word=...)`, preventing length-5 code/word collision).
  - `lexical_constraint_search` - single-turn 4/5/6/7-letter English word constraint retrieval (disjoint from eval targets), including high-entropy opener coverage and zero-fixed midgame constraints in a unified `Word(len=L)` ledger format.
  - `word_ladder_edit`, `hangman_multi_probe`, and `spelling_index_verify` - character-level uppercase spelling, 1-letter edits, and multi-probe English lexical literacy.
- **Wordle** was strictly held out and used **only** for zero-shot evaluation ([wordle_eval.py](src/wordle_eval.py)).

## Strictly held-out zero-shot Wordle progression

Evaluated zero-shot across two strictly held-out Wordle suites on the `300` disjoint `wordle_eval_targets` (`wordle_play`: full 6-guess play from scratch, `n=64`, seed `50000+`; `wordle_midgame`: 4 guesses remaining after 2 standard openers, `n=64`, seed `60000+`; `<=256` tok/turn):

| Checkpoint | Pure train time | `wordle_play` (n=64) | `wordle_midgame` (n=64) | 2-suite avg | Valid word % (play / mid) | Consistent % (play / mid) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1_base` (`18.08B` tok) | `9.51h` | `0.00%` | `0.00%` | `0.00%` | `0.0% / 68.0%` | `0.0% / 0.0%` |
| `stage2_midtrain` (`25.64B` tok, 14 fixed tags) | `13.87h` | `0.00%` | `0.00%` | `0.00%` | `20.0% / 28.0%` | `100.0% / 0.0%` |
| `stage2b_refresh` (`26.93B` tok, 350k+ open tags) | `14.62h` | `4.69%` (`avg 4.33`) | `15.62%` (`avg 4.40`) | `10.16%` | `47.6% / 45.5%` | `64.3% / 26.8%` |
| **`stage3_sft`** (`180k` non-Wordle eps) | `14.96h` | **`7.81%`** (`avg 4.40`) | `14.06%` (`avg 4.33`) | **`10.94%`** | **`65.2% / 61.8%`** | `55.5% / 29.7%` |
| **`stage4_grpo`** (`best.pt`, step 30) | `17.81h` | `4.69%` (`avg 3.33`) | **`17.19%`** (`avg 4.73`) | **`10.94%`** | `53.1% / 58.0%` | `50.4% / 27.7%` |
| `stage4_grpo` (`final.pt`, step 200) | `17.81h` | `1.56%` (`avg 3.00`) | `14.06%` (`avg 5.22`) | `7.81%` | `47.7% / 58.2%` | `61.5% / 25.7%` |

- **Key takeaways:**
  - **Open-vocabulary tag & tool disentanglement was decisive for zero-shot transfer:** With only 14 fixed tag triplets (`GOLD/BLUE/DARK` being the lone color triplet) and `("guess", "word")` shared by 5-slot Mastermind codes, `stage2_midtrain` / SFT v1 collapsed unseen `GREEN/YELLOW/GRAY` onto `GOLD/BLUE/DARK` and emitted non-word codes (`"01234"`, `"BBBBB"`) whenever `len=5` (`0.0%` solve). Expanding to 350k+ combinatorial non-Wordle tag triplets and separating code tools (`*_code`/`try_pin`, `len in {4,5,6,7}`) immediately unlocked **100% verbatim zero-shot tag copying** (`Tags(exact='GREEN', moved='YELLOW', absent='GRAY')`), valid 5-letter English openers (e.g. `STAGE`), and zero-shot Wordle solves (`0.0%` -> **`7.81%`** full play at `stage3_sft`, **`17.19%`** midgame at `stage4_grpo/best.pt`).
  - **Where a 218M zero-Wordle model is still bottlenecked:** Even with `100%` tool-format accuracy and verbatim `GREEN/YELLOW/GRAY` parsing, a 218M model trained with zero 5-letter Wordle games still drops ~35-42% of guesses to near-words or constraint slips under multi-turn 5-letter BPE spelling pressure (`~28-56%` consistent guess rate), showing why Wordle remains much harder for small zero-shot models than closed-state grid tasks like Sudoku or FrozenLake.
  - **Gemma 4 E2B-it comparison:** In our earlier `6,144`-token cap evaluation (`n=32/suite`, with `13/32` play and `8/32` midgame truncations), `google/gemma-4-E2B-it` (`5.1B` total / `E2B` active params, ~23x larger) scored `40.6%` on `wordle_play` and `56.3%` on `wordle_midgame`; [eval_gemma4_wordle.py](src/eval_gemma4_wordle.py) provides the zero-truncation (`max_new_tokens=16384`) harness on the exact same seeds (`50000+`, `60000+`).

## Repository structure (`src/`)
- `config.py`, `model.py`, `tokenizer_utils.py` - `MiniAgent-218M` architecture (`16L x 1024`, `d_ff=2560`, `8Q/2KV` GQA, RoPE/QK-Norm, zero-recompute `chunked_ce_loss_and_grads`, last-token prefill logits projection) and unified `<tools>` chat/tool formatting.
- `word_lists.py`, `lexical_envs.py`, `prepare_lexical_data.py`, `train_grpo_lexical.py` - Strictly disjoint word lists, 7 non-Wordle lexical/deduction environments (350k+ combinatorial non-Wordle feedback tags), parallel shard/SFT data prep, and 8-chip on-policy GRPO RL trainer.
- `train_pretrain.py`, `train_sft.py` - Multi-chip Stage 1-2b pre-training/mid-training (8-way sharded Muon + AdamW, WSD schedule, CPU batch prefetching, compiled `chunked_ce_loss_and_grads`) and Stage 3 assistant-masked SFT.
- `generation.py`, `wordle_eval.py`, `eval_gemma4_wordle.py` - Dual-bucket static KV-cache TPU generator, strictly held-out 2-suite Wordle evaluator (`wordle_play`, `wordle_midgame`), and zero-truncation Gemma 4 E2B-it baseline harness.
- `tpu_dist.py`, `launch_tpu.py` - 8-chip TorchTPU launcher (`set_tpu_launch_env`), fused BF16 `funcol.all_reduce`, and multi-chip `tpu-info` telemetry.
