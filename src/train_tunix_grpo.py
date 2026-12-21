#!/usr/bin/env python3
"""Stages 4 & 5: Clean Multi-Turn GRPO RL with Tunix Native Rollout (flax.nnx, 8x TPU v5e).

Teaching-oriented implementation using:
- Tunix native `VanillaRollout` (`tunix.rl.rollout.vanilla_rollout.VanillaRollout`)
- Simple 8-chip data parallelism (`jax.make_mesh((8, 1), ("fsdp", "tp"))`, zero `shard_map` or `jax.device_put`)
- Grain (`grain.MapDataset`) for shuffling and batching collected RL trajectories
- Plain unchunked GRPO + Tunix `selective_log_softmax` + `compute_kl_divergence(..., method="low_var_kl")`
  (zero `custom_vjp`, zero fused/chunked kernels)
- `--env_mode csp` (Stage 4: 7 non-Sudoku CSPs) or `--env_mode sudoku` (Stage 5: disjoint Sudoku boards)
"""
import argparse
import glob
import json
import os
import random
import shutil
import time
from typing import Any, Dict, List, Optional, Tuple

import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax import nnx
from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
from safetensors.flax import save_file as save_safetensors
from transformers import AutoConfig
from tunix.models.gemma3 import model as tunix_gemma3
from tunix.models.gemma3 import params_safetensors
from tunix.rl import common as rl_common
from tunix.rl.rollout import base_rollout, vanilla_rollout
from tunix.sft import utils as sft_utils

try:
    import wandb
except ImportError:
    wandb = None

from csp_envs import fmt_tool_resp, make_csp_env
from sudoku_eval_tunix import HeldOutSudokuEnv, SUDOKU_TOOL_SCHEMA
from tokenizer_utils import (
    EOT_TOKEN,
    GEMMA3_TOKENIZER_ID,
    IM_END_TOKEN,
    encode_text,
    format_chat,
    load_gemma3_tokenizer,
    parse_tool_calls,
    tokenize_chat_with_assistant_mask,
)


def load_tunix_gemma3(
    ckpt_dir: str,
    mesh: jax.sharding.Mesh,
    *,
    param_dtype: jnp.dtype = jnp.float32,
    remat: bool = False,
) -> tunix_gemma3.Gemma3:
    """Load Tunix Gemma 3 270M from HF `*.safetensors` or Orbax onto a DP mesh."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    cfg = tunix_gemma3.ModelConfig.gemma3_270m(
        sharding_config=tunix_gemma3.ShardingConfig.get_default_sharding(is_sampling=True)
    )
    cfg.param_dtype = param_dtype
    cfg.remat_config = tunix_gemma3.RematConfig.BLOCK if remat else tunix_gemma3.RematConfig.NONE
    if glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        with jax.set_mesh(mesh):
            model = params_safetensors.create_model_from_safe_tensors(
                ckpt_dir, cfg, mesh=mesh, dtype=param_dtype
            )
        print(f"[tunix] Loaded HF safetensors from {ckpt_dir}", flush=True)
        return model
    with jax.set_mesh(mesh):
        model = tunix_gemma3.Gemma3(cfg, rngs=nnx.Rngs(0))
        rep = NamedSharding(mesh, P())
        target = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, param_dtype, sharding=rep),
            nnx.to_pure_dict(nnx.state(model, nnx.Param)),
        )
        nnx.update(model, ocp.StandardCheckpointer().restore(ckpt_dir, target))
    print(f"[tunix] Loaded Orbax checkpoint from {ckpt_dir}", flush=True)
    return model


def save_tunix_gemma3(model: tunix_gemma3.Gemma3, ckpt_dir: str, meta: Dict[str, Any]) -> None:
    """Save Tunix Gemma 3 parameters to Orbax in BF16 (atomic swap)."""
    ckpt_dir = os.path.abspath(os.path.expanduser(ckpt_dir))
    os.makedirs(os.path.dirname(ckpt_dir), exist_ok=True)
    tmp_dir = ckpt_dir + ".tmp"
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    pure = jax.tree.map(
        lambda x: jnp.asarray(x, dtype=jnp.bfloat16),
        nnx.to_pure_dict(nnx.state(model, nnx.Param)),
    )
    ckptr = ocp.StandardCheckpointer()
    ckptr.save(tmp_dir, pure)
    ckptr.wait_until_finished()
    with open(os.path.join(tmp_dir, "tunix_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)
    os.replace(tmp_dir, ckpt_dir)

def export_tunix_gemma3_to_hf(model: tunix_gemma3.Gemma3, out_dir: str, tok) -> None:
    """Export Tunix Gemma 3 270M to standard HF `model.safetensors` + `config.json` + tokenizer (for vLLM/SGLang)."""
    cfg = tunix_gemma3.ModelConfig.gemma3_270m()
    hf_state = params_safetensors.export_to_hf_state_dict(
        model, cfg, hf_variant=params_safetensors.HfVariant.CAUSAL_LM
    )
    hf_state = {k: jax.device_get(jnp.asarray(v, dtype=jnp.bfloat16)) for k, v in hf_state.items()}
    os.makedirs(out_dir, exist_ok=True)
    save_safetensors(hf_state, os.path.join(out_dir, "model.safetensors"))
    AutoConfig.from_pretrained(GEMMA3_TOKENIZER_ID).save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    print(f"[tunix] Exported {len(hf_state)} HF tensors -> {out_dir}/model.safetensors", flush=True)


SUDOKU_FAMILY_SPECS = {
    "sudoku_4x4": (2, 2, 7, 12),
    "sudoku_6x6": (2, 3, 10, 16),
    "sudoku_9x9_easy": (3, 3, 10, 16),
    "sudoku_9x9_med": (3, 3, 36, 1),
}


def _build_heldout_sudoku_signatures() -> set:
    """Collect initial board signatures of all 264 held-out Sudoku eval boards."""
    sigs = set()
    for br, bc, n_puz, n_blk, base_seed in [
        (2, 2, 64, 7, 10000),
        (2, 3, 64, 10, 20000),
        (3, 3, 40, 10, 30000),
        (3, 3, 96, 36, 40000),
    ]:
        for k in range(n_puz):
            env = HeldOutSudokuEnv(br, bc, n_blk, seed=base_seed + k)
            sigs.add(tuple(tuple(r) for r in env.board))
    return sigs


def _make_sudoku_train_env(family: str, seed: int, heldout_sigs: set):
    """Instantiate a Sudoku env guaranteed disjoint from all 264 held-out boards."""
    br, bc, n_blk, max_turns = SUDOKU_FAMILY_SPECS[family]
    cur_seed = seed
    while True:
        env = HeldOutSudokuEnv(br, bc, n_blk, seed=cur_seed)
        if tuple(tuple(r) for r in env.board) not in heldout_sigs:
            env.tool_schema = SUDOKU_TOOL_SCHEMA
            env.max_turns = max_turns
            return env
        cur_seed += 1_000_003


def run_multi_turn_rollouts(
    rollout: vanilla_rollout.VanillaRollout,
    tok,
    eos_ids: List[int],
    specs: List[dict],
    prefill_len: int = 1536,
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: Optional[float] = 0.95,
    seed: int = 0,
    heldout_sigs: Optional[set] = None,
) -> Tuple[List[dict], List[float], List[dict]]:
    """Run batched multi-turn interactive rollouts in a single `VanillaRollout.generate` call per turn."""
    envs = []
    for sp in specs:
        fam = sp["family"]
        if fam in SUDOKU_FAMILY_SPECS:
            envs.append(_make_sudoku_train_env(fam, seed=sp["seed"], heldout_sigs=heldout_sigs or set()))
        else:
            envs.append(make_csp_env(fam, seed=sp["seed"], difficulty=sp.get("difficulty", "medium")))

    states = []
    for sp, env in zip(specs, envs):
        init_blanks = getattr(env, "n_blanks", max(1, env.max_turns - 6))
        states.append({
            "family": sp["family"],
            "env": env,
            "tools": env.tool_schema,
            "messages": env.prompt_messages(),
            "done": False,
            "solved": False,
            "init_blanks": max(1, init_blanks),
            "malformed": 0,
            "max_turns": min(sp.get("max_turns", env.max_turns), 16),
        })

    eos_set = set(eos_ids)
    batch_size = len(states)
    max_global_turns = max((st["max_turns"] for st in states), default=0)
    for turn in range(max_global_turns):
        active_idxs = [i for i, st in enumerate(states) if not st["done"] and turn < st["max_turns"]]
        if not active_idxs:
            break

        prompts = [
            encode_text(tok, format_chat(states[i]["messages"], tools=states[i]["tools"], add_generation_prompt=True))[-prefill_len:]
            for i in active_idxs
        ]
        padded = prompts + [prompts[0]] * (batch_size - len(prompts))
        rcfg = base_rollout.RolloutConfig(
            max_tokens_to_generate=max_new_tokens,
            max_prompt_length=prefill_len,
            temperature=temperature,
            top_p=top_p if temperature > 0 else None,
            top_k=128 if temperature > 0 else None,
            seed=jax.random.PRNGKey(seed * 31 + turn) if temperature > 0 else None,
            eos_tokens=eos_ids,
        )
        out = rollout.generate(None, rcfg, prompt_token_ids=padded)
        gen_lists = [[int(t) for t in np.asarray(toks).tolist()] for toks in out.tokens[: len(active_idxs)]]

        for idx, g_ids in zip(active_idxs, gen_lists):
            st = states[idx]
            clean_ids = [t for t in g_ids if t not in eos_set]
            text = tok.decode(clean_ids, skip_special_tokens=False).strip()
            st["messages"].append({"role": "assistant", "content": text})

            calls, bad = parse_tool_calls(text)
            st["malformed"] += bad
            if not calls:
                if turn + 1 >= st["max_turns"] or st["malformed"] >= 2:
                    st["done"] = True
                else:
                    st["messages"].append({
                        "role": "tool",
                        "content": fmt_tool_resp({"ok": False, "error": "No valid <tool_call> found. Emit a valid tool call."}),
                    })
                    st["malformed"] += 1
                continue

            resp, solved = st["env"].step(calls[0].get("arguments", {}))
            st["messages"].append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif st["env"].invalid_moves >= 4:
                st["done"] = True

    rewards, infos = [], []
    for st in states:
        env = st["env"]
        if st["family"] == "sudoku_9x9_med":
            correct = 1.0 if getattr(env, "exact_moves", 0) >= 1 else 0.0
            valid_bonus = 0.25 if (env.valid_moves >= 1 and correct < 0.5) else 0.0
            r = correct + valid_bonus - 0.10 * env.invalid_moves - 0.12 * st["malformed"]
        elif st["family"] in SUDOKU_FAMILY_SPECS:
            correct = 1.0 if st["solved"] else 0.0
            exact_prog = min(1.0, getattr(env, "exact_moves", 0) / max(1, st["init_blanks"]))
            prog = min(1.0, env.valid_moves / max(1, st["init_blanks"]))
            r = correct + 0.25 * exact_prog + 0.15 * prog - 0.06 * env.invalid_moves - 0.08 * st["malformed"]
        else:
            correct = 1.0 if st["solved"] else 0.0
            prog = min(1.0, env.valid_moves / max(1, st["init_blanks"]))
            r = correct + 0.35 * prog - 0.06 * env.invalid_moves - 0.08 * st["malformed"]
        rewards.append(float(r))
        infos.append({"env": st["family"], "correct": correct})
    return states, rewards, infos


def build_trajectory_example(
    tok,
    st: dict,
    max_seq_len: int = 1792,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert multi-turn rollout state into fixed-length `(x, y, assistant_mask)` arrays."""
    eot = tok.convert_tokens_to_ids(EOT_TOKEN)
    ep_ids, bool_mask = tokenize_chat_with_assistant_mask(tok, st["messages"], tools=st["tools"])
    ep_mask = [1.0 if m else 0.0 for m in bool_mask]

    if len(ep_ids) < 4:
        return None
    if len(ep_ids) > max_seq_len + 1:
        ep_ids = ep_ids[-(max_seq_len + 1) :]
        ep_mask = ep_mask[-(max_seq_len + 1) :]

    x, y, m = ep_ids[:-1], ep_ids[1:], ep_mask[1:]
    if sum(m) < 1.0:
        return None
    pad = max_seq_len - len(x)
    if pad > 0:
        x = x + [eot] * pad
        y = y + [0] * pad
        m = m + [0.0] * pad
    return np.asarray(x, dtype=np.int32), np.asarray(y, dtype=np.int32), np.asarray(m, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_mode", type=str, default="csp", choices=["csp", "sudoku"])
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--ref_ckpt", type=str, default="")
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage4_grpo"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/logs/stage4_grpo.jsonl"))
    parser.add_argument("--grpo_steps", type=int, default=180)
    parser.add_argument("--prompts_per_step", type=int, default=8)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_per_device_batch", type=int, default=1)
    parser.add_argument("--train_seq_len", type=int, default=1792)
    parser.add_argument("--prefill_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3.0e-6)
    parser.add_argument("--kl_beta", type=float, default=0.08)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--clip_eps_high", type=float, default=0.28)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--save_every", type=int, default=30)
    parser.add_argument("--max_hours", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-maxtext-tunix")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-maxtext-tunix-v5e8")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/wandb"))
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    log_file = os.path.abspath(os.path.expanduser(args.log_file))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    n_devices = jax.device_count()
    mesh = jax.make_mesh((n_devices, 1), ("fsdp", "tp"), axis_types=(AxisType.Auto, AxisType.Auto))
    rng = random.Random(args.seed)
    tok = load_gemma3_tokenizer()
    eot_id = tok.convert_tokens_to_ids(EOT_TOKEN)
    eos_ids = [eot_id, tok.convert_tokens_to_ids(IM_END_TOKEN)]

    global_rollout_batch = args.prompts_per_step * args.group_size
    global_train_batch = args.train_per_device_batch * n_devices
    stage_tag = "stage5_grpo_sudoku" if args.env_mode == "sudoku" else "stage4_grpo"
    heldout_sigs = _build_heldout_sudoku_signatures() if args.env_mode == "sudoku" else None

    print(
        f"=== Tunix {stage_tag} (Native VanillaRollout + plain GRPO, chips={n_devices}) ===\n"
        f"  rollout_B={global_rollout_batch} ({args.prompts_per_step}x{args.group_size}), "
        f"train_B={global_train_batch} ({args.train_per_device_batch}/chip), "
        f"T={args.train_seq_len}, lr={args.lr}, kl_beta={args.kl_beta}, max_hours={args.max_hours}",
        flush=True,
    )

    wb_run = None
    if wandb is not None and args.wandb_project:
        os.makedirs(args.wandb_dir, exist_ok=True)
        try:
            wb_run = wandb.init(
                project=args.wandb_project,
                group=args.wandb_group,
                name=stage_tag,
                dir=args.wandb_dir,
                config={**vars(args), "n_devices": n_devices},
            )
        except Exception as e:
            print(f"[W&B] Init warning: {e}", flush=True)

    ref_path = args.ref_ckpt if args.ref_ckpt else args.init_from
    policy = load_tunix_gemma3(args.init_from, mesh, param_dtype=jnp.float32, remat=True)
    ref_model = load_tunix_gemma3(ref_path, mesh, param_dtype=jnp.bfloat16, remat=False)
    rollout_model = load_tunix_gemma3(args.init_from, mesh, param_dtype=jnp.bfloat16, remat=False)

    cache_cfg = base_rollout.CacheConfig(
        cache_size=args.prefill_len + args.max_new_tokens,
        num_layers=18,
        num_kv_heads=1,
        head_dim=256,
    )
    with jax.set_mesh(mesh):
        rollout = vanilla_rollout.VanillaRollout(rollout_model, tok, cache_cfg)

    warmup_steps = min(max(0, args.grpo_steps - 1), min(10, max(5, int(0.05 * args.grpo_steps))))
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.lr / max(1, warmup_steps),
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=max(2, args.grpo_steps),
        end_value=args.lr * 0.2,
    )
    opt_tx = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(learning_rate=lr_schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.01),
    )
    with jax.set_mesh(mesh):
        rl_opt = nnx.Optimizer(policy, opt_tx, wrt=nnx.Param)

    # Plain, readable JAX/Tunix GRPO functions (zero custom_vjp, zero shard_map, zero chunking)
    @nnx.jit
    def compute_logps(model, x, y):
        x = jax.lax.with_sharding_constraint(x, P("fsdp", None))
        y = jax.lax.with_sharding_constraint(y, P("fsdp", None))
        B, T = x.shape
        pos = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T))
        mask = sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
        logits, _ = model(x, pos, None, mask)
        return rl_common.selective_log_softmax(logits, jnp.maximum(y, 0))

    @nnx.jit
    def grpo_microbatch_grad(model, x, y, old_lp, ref_lp, adv, tok_w):
        x = jax.lax.with_sharding_constraint(x, P("fsdp", None))
        y = jax.lax.with_sharding_constraint(y, P("fsdp", None))
        old_lp = jax.lax.with_sharding_constraint(old_lp, P("fsdp", None))
        ref_lp = jax.lax.with_sharding_constraint(ref_lp, P("fsdp", None))
        adv = jax.lax.with_sharding_constraint(adv, P("fsdp"))
        tok_w = jax.lax.with_sharding_constraint(tok_w, P("fsdp", None))

        def loss_fn(mdl):
            B, T = x.shape
            pos = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32), (B, T))
            mask = sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
            logits, _ = mdl(x, pos, None, mask)
            new_lp = rl_common.selective_log_softmax(logits, jnp.maximum(y, 0))
            ratio = jnp.exp(jnp.clip(new_lp - old_lp, -10.0, 10.0))
            clipped = jnp.clip(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps_high)
            pg = -jnp.minimum(ratio * adv[:, None], clipped * adv[:, None])
            kl = jnp.clip(rl_common.compute_kl_divergence(new_lp, ref_lp, method="low_var_kl"), 0.0, 20.0)
            pg_loss = jnp.sum(pg * tok_w)
            kl_loss = jnp.sum(kl * tok_w)
            return pg_loss + args.kl_beta * kl_loss, (pg_loss, kl_loss)

        (_, (pg_l, kl_l)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        return grads, pg_l, kl_l

    @nnx.jit
    def apply_grads(model, opt, total_grads):
        gn = optax.global_norm(total_grads)
        opt.update(model, total_grads)
        return gn

    if args.env_mode == "sudoku":
        step_plan = [
            "sudoku_4x4"] * 3 + ["sudoku_6x6"] * 5 + ["sudoku_9x9_easy"] * 4 + ["sudoku_9x9_med"] * 4
        val_specs = (
            [{"family": "sudoku_4x4", "seed": 600_000_000 + k} for k in range(16)]
            + [{"family": "sudoku_6x6", "seed": 610_000_000 + k} for k in range(16)]
            + [{"family": "sudoku_9x9_easy", "seed": 620_000_000 + k} for k in range(16)]
            + [{"family": "sudoku_9x9_med", "seed": 630_000_000 + k} for k in range(16)]
        )
        train_seed_lo, train_seed_hi = 500_000_000, 590_000_000
    else:
        step_plan = (
            ["grid_set_ops"] * 4 + ["grid_set_ops_sparse"] * 4
            + ["futoshiki"] * 2 + ["kenken"] * 2 + ["graph_coloring"] * 2
            + ["skyscrapers", "minesweeper"]
        )
        val_specs = (
            [{"family": "grid_set_ops", "seed": 90_000_000 + k, "difficulty": "medium"} for k in range(12)]
            + [{"family": "grid_set_ops_sparse", "seed": 96_000_000 + k, "difficulty": "medium"} for k in range(12)]
            + [{"family": "futoshiki", "seed": 91_000_000 + k, "difficulty": "medium"} for k in range(8)]
            + [{"family": "kenken", "seed": 92_000_000 + k, "difficulty": "medium"} for k in range(8)]
            + [{"family": "graph_coloring", "seed": 93_000_000 + k, "difficulty": "medium"} for k in range(8)]
            + [{"family": "skyscrapers", "seed": 94_000_000 + k, "difficulty": "medium"} for k in range(8)]
            + [{"family": "minesweeper", "seed": 95_000_000 + k, "difficulty": "medium"} for k in range(8)]
        )
        train_seed_lo, train_seed_hi = 10_000_000, 80_000_000

    def run_val_eval(step_num: int) -> Tuple[float, float]:
        with jax.set_mesh(mesh):
            rollout.update_params(nnx.state(policy, nnx.Param))
            _, v_rews, v_infos = run_multi_turn_rollouts(
                rollout, tok, eos_ids, val_specs,
                prefill_len=args.prefill_len,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                heldout_sigs=heldout_sigs,
            )
        acc = float(np.mean([inf["correct"] for inf in v_infos])) if v_infos else 0.0
        mr = float(np.mean(v_rews)) if v_rews else 0.0
        by_env: Dict[str, List[float]] = {}
        for inf in v_infos:
            by_env.setdefault(inf["env"], []).append(inf["correct"])
        env_sum = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env.items())}
        print(f"[{stage_tag} VAL] step={step_num} | acc={acc*100:.1f}% | mean_r={mr:.3f} | by_env={env_sum}", flush=True)
        with open(log_file, "a") as lf:
            lf.write(json.dumps({"stage": stage_tag, "event": "val", "step": step_num, "val_acc": round(acc, 4), "val_mean_r": round(mr, 4), "by_env": env_sum}) + "\n")
        if wb_run is not None:
            wb_run.log({"val_rl/acc": acc, "val_rl/mean_reward": mr, **{f"val_rl/{k}": v for k, v in env_sum.items()}}, step=step_num)
        return acc, mr

    best_val_acc, best_val_r = run_val_eval(0)
    save_tunix_gemma3(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": 0, "val_acc": round(best_val_acc, 4), "val_r": round(best_val_r, 4)})

    t_start = time.time()
    reward_hist: List[float] = []
    last_step = 0

    for step in range(args.grpo_steps):
        gstep = step + 1
        last_step = gstep
        t_step = time.time()

        all_specs = [
            {"family": step_plan[i % len(step_plan)], "seed": rng.randint(train_seed_lo, train_seed_hi), "difficulty": rng.choice(["easy", "medium"])}
            for i in range(args.prompts_per_step)
        ]
        expanded = [sp for sp in all_specs for _ in range(args.group_size)]

        with jax.set_mesh(mesh):
            rollout.update_params(nnx.state(policy, nnx.Param))
            states, rewards, infos = run_multi_turn_rollouts(
                rollout, tok, eos_ids, expanded,
                prefill_len=args.prefill_len,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed + gstep,
                heldout_sigs=heldout_sigs,
            )
        t_rollout = time.time() - t_step

        r_arr = np.array(rewards, dtype=np.float32).reshape(args.prompts_per_step, args.group_size)
        c_arr = np.array([float(inf["correct"]) for inf in infos], dtype=np.float32).reshape(args.prompts_per_step, args.group_size)
        adv_mat = np.zeros_like(r_arr, dtype=np.float32)
        mixed_groups = 0
        for p_idx in range(args.prompts_per_step):
            gc, gr = c_arr[p_idx], r_arr[p_idx]
            if (gc.max() >= 0.5 and gc.min() < 0.5) or (float(gr.std()) > 0.12):
                mixed_groups += 1
                score = gc + 0.25 * gr if (gc.max() >= 0.5 and gc.min() < 0.5) else gr
                mu, sd = float(score.mean()), float(score.std())
                if sd > 1e-4:
                    adv_mat[p_idx] = np.clip((score - mu) / (sd + 1e-4), -1.5, 1.5)

        trajs = []
        for st, adv in zip(states, adv_mat.reshape(-1)):
            if abs(float(adv)) < 1e-5:
                continue
            built = build_trajectory_example(tok, st, max_seq_len=args.train_seq_len)
            if built is not None:
                x, y, m = built
                trajs.append({"x": x, "y": y, "m": m, "adv": np.float32(adv)})

        mean_r = float(np.mean(rewards)) if rewards else 0.0
        reward_hist.append(mean_r)
        moving_r = float(np.mean(reward_hist[-20:]))
        n_active = len(trajs)
        if n_active < 2:
            print(f"[{stage_tag}] step={gstep:3d} | r={mean_r:.3f} | active={n_active} (skipped) | roll={t_rollout:.1f}s", flush=True)
            continue

        # Normalize per-token weights so each active trajectory contributes equally, then pad to multiple of global_train_batch
        for tr in trajs:
            m = tr.pop("m")
            tr["w"] = (m / max(float(m.sum()), 1.0)) / float(n_active)
        n_pad = (-n_active) % global_train_batch
        for _ in range(n_pad):
            trajs.append({
                "x": np.full(args.train_seq_len, eot_id, dtype=np.int32),
                "y": np.zeros(args.train_seq_len, dtype=np.int32),
                "w": np.zeros(args.train_seq_len, dtype=np.float32),
                "adv": np.float32(0.0),
            })

        # Use Grain to shuffle and batch the collected trajectories cleanly
        traj_ds = grain.MapDataset.source(trajs).shuffle(seed=args.seed + gstep).batch(
            global_train_batch, drop_remainder=True
        )
        with jax.set_mesh(mesh):
            total_grads = None
            total_pg = 0.0
            total_kl = 0.0
            for mb in traj_ds:
                old_lp = compute_logps(policy, mb["x"], mb["y"])
                ref_lp = compute_logps(ref_model, mb["x"], mb["y"])
                mb_grads, pg_l, kl_l = grpo_microbatch_grad(
                    policy, mb["x"], mb["y"], old_lp, ref_lp, mb["adv"], mb["w"]
                )
                total_grads = mb_grads if total_grads is None else jax.tree.map(jnp.add, total_grads, mb_grads)
                total_pg += float(pg_l)
                total_kl += float(kl_l)
            last_gn = float(apply_grads(policy, rl_opt, total_grads))
            del total_grads

        dt_step = time.time() - t_step
        by_env: Dict[str, List[float]] = {}
        for inf in infos:
            by_env.setdefault(inf["env"], []).append(inf["correct"])
        acc_sum = {k: round(float(np.mean(v)), 3) for k, v in sorted(by_env.items())}
        rec = {
            "stage": stage_tag,
            "step": gstep,
            "mean_reward": round(mean_r, 4),
            "moving_reward": round(moving_r, 4),
            "mixed_groups": mixed_groups,
            "active_trajs": n_active,
            "pg_loss": round(total_pg, 4),
            "kl": round(total_kl, 4),
            "grad_norm": round(last_gn, 3),
            "acc": acc_sum,
            "rollout_s": round(t_rollout, 1),
            "step_s": round(dt_step, 1),
            "elapsed_min": round((time.time() - t_start) / 60.0, 1),
        }
        print(
            f"[{stage_tag}] step={gstep:3d}/{args.grpo_steps} | r={mean_r:.3f} (ma={moving_r:.3f}) | "
            f"kl={total_kl:.4f} | gn={last_gn:.2f} | mix={mixed_groups}/{args.prompts_per_step} act={n_active}/{global_rollout_batch} | "
            f"acc={acc_sum} | roll={t_rollout:.1f}s tot={dt_step:.1f}s | {rec['elapsed_min']:.1f}m",
            flush=True,
        )
        with open(log_file, "a") as lf:
            lf.write(json.dumps(rec) + "\n")
        if wb_run is not None:
            wb_run.log(
                {
                    "rl/mean_reward": rec["mean_reward"],
                    "rl/moving_reward": rec["moving_reward"],
                    "rl/pg_loss": rec["pg_loss"],
                    "rl/kl": rec["kl"],
                    "rl/grad_norm": rec["grad_norm"],
                    "rl/active_trajs": n_active,
                    "perf/rollout_sec": t_rollout,
                    "perf/step_sec": dt_step,
                    **{f"rl_train/{k}": v for k, v in acc_sum.items()},
                },
                step=gstep,
            )

        if (step + 1) % args.eval_every == 0:
            va, vr = run_val_eval(gstep)
            if (va > best_val_acc) or (va == best_val_acc and vr >= best_val_r):
                best_val_acc, best_val_r = va, vr
                save_tunix_gemma3(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": gstep, "val_acc": round(va, 4), "val_r": round(vr, 4)})
                print(f"[{stage_tag}] Saved new best (val_acc={va*100:.1f}%)", flush=True)

        if (step + 1) % args.save_every == 0:
            save_tunix_gemma3(policy, os.path.join(out_dir, "latest"), meta={"stage": stage_tag, "step": gstep})

        if (time.time() - t_start) / 3600.0 >= args.max_hours:
            print(f"[{stage_tag}] Reached max_hours={args.max_hours:.2f}h at step {step+1}. Stopping.", flush=True)
            break

    final_acc, final_r = run_val_eval(last_step)
    save_tunix_gemma3(policy, os.path.join(out_dir, "final"), meta={"stage": stage_tag, "step": last_step, "val_acc": round(final_acc, 4), "val_r": round(final_r, 4)})
    if final_acc > best_val_acc or (final_acc == best_val_acc and final_r >= best_val_r):
        save_tunix_gemma3(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": last_step, "val_acc": round(final_acc, 4), "val_r": round(final_r, 4)})
    best_model = load_tunix_gemma3(os.path.join(out_dir, "best"), mesh, param_dtype=jnp.bfloat16, remat=False)
    export_tunix_gemma3_to_hf(best_model, os.path.join(out_dir, "best"), tok)
    latest_path = os.path.join(out_dir, "latest")
    if os.path.exists(latest_path):
        shutil.rmtree(latest_path, ignore_errors=True)
    print(f"=== Tunix {stage_tag} Complete | best_val_acc={max(best_val_acc, final_acc)*100:.1f}% ===", flush=True)
    if wb_run is not None:
        try:
            wb_run.finish()
        except Exception:
            pass


if __name__ == "__main__":
    main()
