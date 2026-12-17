#!/usr/bin/env python3
"""Stage 4: Pure On-Policy Multi-Turn GRPO RL on Non-Sudoku CSP Environments (Tunix flax.nnx, 8x TPU v5e).

Strictly excludes Sudoku! Trains on interactive multi-turn play across:
  futoshiki, kenken, graph_coloring, skyscrapers, grid_set_ops (4x4..9x9), grid_set_ops_sparse (6x6..9x9), minesweeper.

Uses Tunix `Gemma3` (`flax.nnx`), Tunix `rl.common.compute_kl_divergence` (`low_var_kl`),
`shard_map` + `custom_vjp` fused 16-chunk GRPO+KL kernel (zero HBM logit blowup, single psum),
and 8-chip data-parallel KV-cached `TunixBatchedRollout`.
"""
import argparse
import functools
import json
import math
import os
import random
import shutil
import time
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
import optax
from flax import nnx
from jax.sharding import PartitionSpec as P
from tunix.rl import common as tunix_rl_common
from tunix.sft import utils as tunix_sft_utils

try:
    import wandb
except ImportError:
    wandb = None

from csp_envs import fmt_tool_resp, make_csp_env
from sudoku_eval_tunix import HeldOutSudokuEnv, SUDOKU_TOOL_SCHEMA
from tokenizer_utils import MiniAgentTokenizer, parse_tool_calls
from tunix_rollout import (
    TunixBatchedRollout,
    forward_hidden_tunix,
    load_tunix_model,
    make_tunix_mesh,
    save_tunix_ckpt,
)

SUDOKU_FAMILY_SPECS = {
    "sudoku_4x4": (2, 2, 7, 12),
    "sudoku_6x6": (2, 3, 10, 16),
    "sudoku_9x9_easy": (3, 3, 10, 16),
    "sudoku_9x9_med": (3, 3, 36, 1),
}


def _build_heldout_sudoku_signatures() -> set:
    """Collect exact initial board signatures of all 264 held-out Sudoku eval boards."""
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
    """Instantiate a Sudoku training/val env guaranteed disjoint from all 264 held-out boards."""
    br, bc, n_blk, max_turns = SUDOKU_FAMILY_SPECS[family]
    cur_seed = seed
    while True:
        env = HeldOutSudokuEnv(br, bc, n_blk, seed=cur_seed)
        if tuple(tuple(r) for r in env.board) not in heldout_sigs:
            env.tool_schema = SUDOKU_TOOL_SCHEMA
            env.max_turns = max_turns
            return env
        cur_seed += 1_000_003


def run_csp_rollouts(
    rollout: TunixBatchedRollout,
    tok: MiniAgentTokenizer,
    specs: List[dict],
    max_new_tokens: int = 256,
    temperature: float = 0.85,
    top_p: float = 0.95,
    heldout_sigs: Optional[set] = None,
) -> Tuple[List[dict], List[float], List[dict]]:
    """Run batched multi-turn interactive rollouts across CSP or Sudoku environments."""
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
            "assistant_texts": [],
            "done": False,
            "solved": False,
            "init_blanks": max(1, init_blanks),
            "malformed": 0,
            "max_turns": min(sp.get("max_turns", env.max_turns), 16),
        })

    max_global_turns = max(st["max_turns"] for st in states) if states else 0
    for turn in range(max_global_turns):
        active_idxs = [i for i, st in enumerate(states) if not st["done"] and turn < st["max_turns"]]
        if not active_idxs:
            break

        prompts = []
        for i in active_idxs:
            st = states[i]
            p_str = tok.format_chat(st["messages"], tools=st["tools"], add_generation_prompt=True)
            prompts.append(tok.encode(p_str))

        gen_lists = rollout.generate_many(
            prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p
        )

        for idx, g_ids in zip(active_idxs, gen_lists):
            st = states[idx]
            clean_ids = [t for t in g_ids if t not in (tok.im_end_id, tok.eot_id)]
            text = tok.decode(clean_ids, skip_special_tokens=False).strip()
            st["assistant_texts"].append(text)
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

            call = calls[0]
            env = st["env"]
            resp, solved = env.step(call.get("arguments", {}))
            st["messages"].append({"role": "tool", "content": fmt_tool_resp(resp)})
            if solved:
                st["solved"] = True
                st["done"] = True
            elif env.invalid_moves >= 4:
                st["done"] = True

    rewards, infos = [], []
    for st in states:
        env = st["env"]
        if st["family"] == "sudoku_9x9_med":
            correct = 1.0 if getattr(env, "exact_moves", 0) >= 1 else 0.0
            valid_bonus = 0.25 if (env.valid_moves >= 1 and correct < 0.5) else 0.0
            pen = 0.10 * env.invalid_moves + 0.12 * st["malformed"]
            r = correct + valid_bonus - pen
        elif st["family"] in SUDOKU_FAMILY_SPECS:
            correct = 1.0 if st["solved"] else 0.0
            exact_prog = min(1.0, getattr(env, "exact_moves", 0) / max(1, st["init_blanks"]))
            prog = min(1.0, env.valid_moves / max(1, st["init_blanks"]))
            pen = 0.06 * env.invalid_moves + 0.08 * st["malformed"]
            r = correct + 0.25 * exact_prog + 0.15 * prog - pen
        else:
            correct = 1.0 if st["solved"] else 0.0
            prog = min(1.0, env.valid_moves / max(1, st["init_blanks"]))
            pen = 0.06 * env.invalid_moves + 0.08 * st["malformed"]
            r = correct + 0.35 * prog - pen
        rewards.append(float(r))
        infos.append({
            "env": st["family"],
            "correct": correct,
            "valid_moves": env.valid_moves,
            "invalid_moves": env.invalid_moves,
            "turns": len(st["assistant_texts"]),
        })
    return states, rewards, infos


def build_trajectory_tensor(
    tok: MiniAgentTokenizer,
    st: dict,
    max_seq_len: int = 1792,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Convert multi-turn rollout state into fixed-length (x, y, assistant_mask) arrays."""
    msgs = st["messages"]
    tools = st["tools"]
    ep_ids: List[int] = []
    ep_mask: List[float] = []
    sys_added = False
    nl_ids = tok.encode("\n")
    for m in msgs:
        role = m["role"]
        content = m["content"]
        if role == "system" and tools and not sys_added:
            sys_added = True
            content = tok.format_system_prompt(tools=tools, custom_system=content)
        h_ids = [tok.im_start_id] + tok.encode(f"{role}\n")
        b_ids = tok.encode(content)
        t_ids = [tok.im_end_id] + nl_ids
        ep_ids.extend(h_ids)
        ep_mask.extend([0.0] * len(h_ids))
        ep_ids.extend(b_ids)
        ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(b_ids))
        ep_ids.extend(t_ids)
        ep_mask.extend([1.0 if role == "assistant" else 0.0] * len(t_ids))

    if len(ep_ids) < 4:
        return None
    if len(ep_ids) > max_seq_len + 1:
        ep_ids = ep_ids[-(max_seq_len + 1) :]
        ep_mask = ep_mask[-(max_seq_len + 1) :]

    x = ep_ids[:-1]
    y = ep_ids[1:]
    m = ep_mask[1:]
    if sum(m) < 1.0:
        return None

    pad = max_seq_len - len(x)
    if pad > 0:
        x = x + [tok.eot_id] * pad
        y = y + [0] * pad
        m = m + [0.0] * pad
    return (
        np.asarray(x, dtype=np.int32),
        np.asarray(y, dtype=np.int32),
        np.asarray(m, dtype=np.float32),
    )


def make_sharded_chunked_logps(mesh: jax.sharding.Mesh, lp_chunks: int = 16):
    """Shard-mapped chunked per-token log-prob computation (zero full-vocab materialization)."""

    def _local_lp(h_bf16, w_bf16, y):
        B_loc, T, D = h_bf16.shape
        T_c = T // lp_chunks
        h_c = h_bf16.reshape(B_loc, lp_chunks, T_c, D).transpose(1, 0, 2, 3)
        y_c = jnp.maximum(y, 0).reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)

        def _body(_, inp):
            hc, yc = inp
            logits = jnp.einsum("btd,vd->btv", hc, w_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, yc[..., None], axis=-1)[..., 0]
            return None, (tgt - lse)

        _, lps_c = jax.lax.scan(_body, None, (h_c, y_c))
        return lps_c.transpose(1, 0, 2).reshape(B_loc, T)

    sharded_lp = jax.shard_map(
        _local_lp,
        mesh=mesh,
        in_specs=(P("dp", None, None), P(None, None), P("dp", None)),
        out_specs=P("dp", None),
        check_vma=False,
    )

    @jax.jit
    def compute_logps(graphdef, params_state, x: jax.Array, y: jax.Array) -> jax.Array:
        model = nnx.merge(graphdef, params_state)
        B, T = x.shape
        positions = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
        attn_mask = tunix_sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
        hidden = forward_hidden_tunix(model, x, positions, attn_mask, compute_dtype=jnp.bfloat16)
        w_emb = model.embedder.input_embedding[...].astype(jnp.bfloat16)
        return sharded_lp(hidden, w_emb, y)

    return compute_logps


def make_sharded_fused_grpo_loss(
    mesh: jax.sharding.Mesh,
    lp_chunks: int = 16,
    clip_eps: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.08,
):
    """Fused shard_map + custom_vjp chunked GRPO + Tunix low_var_kl loss (zero one_hot)."""

    @functools.partial(jax.custom_vjp)
    def local_grpo(h_bf16, w_bf16, y, old_lp, ref_lp, adv, tok_w):
        B_loc, T, D = h_bf16.shape
        T_c = T // lp_chunks
        h_c = h_bf16.reshape(B_loc, lp_chunks, T_c, D).transpose(1, 0, 2, 3)
        y_c = jnp.maximum(y, 0).reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        old_c = old_lp.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        ref_c = ref_lp.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        adv_c = jnp.broadcast_to(adv[:, None], (B_loc, T)).reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        w_c = tok_w.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)

        def _fwd_body(carry, inp):
            pg_acc, kl_acc = carry
            hc, yc, oc, rc, ac, wc = inp
            logits = jnp.einsum("btd,vd->btv", hc, w_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, yc[..., None], axis=-1)[..., 0]
            new_lp = tgt - lse
            ratio = jnp.exp(jnp.clip(new_lp - oc, -10.0, 10.0))
            clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high)
            pg = -jnp.minimum(ratio * ac, clipped * ac)
            kl = jnp.clip(tunix_rl_common.compute_kl_divergence(new_lp, rc, method="low_var_kl"), 0.0, 20.0)
            return (pg_acc + jnp.sum(pg * wc), kl_acc + jnp.sum(kl * wc)), None

        (pg_loc, kl_loc), _ = jax.lax.scan(
            _fwd_body, (jnp.float32(0.0), jnp.float32(0.0)), (h_c, y_c, old_c, ref_c, adv_c, w_c)
        )
        pg_tot = jax.lax.psum(pg_loc, "dp")
        kl_tot = jax.lax.psum(kl_loc, "dp")
        return pg_tot + kl_beta * kl_tot, (pg_tot, kl_tot)

    def _fwd(h_bf16, w_bf16, y, old_lp, ref_lp, adv, tok_w):
        B_loc, T, D = h_bf16.shape
        V = w_bf16.shape[0]
        T_c = T // lp_chunks
        h_c = h_bf16.reshape(B_loc, lp_chunks, T_c, D).transpose(1, 0, 2, 3)
        y_c = jnp.maximum(y, 0).reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        old_c = old_lp.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        ref_c = ref_lp.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        adv_c = jnp.broadcast_to(adv[:, None], (B_loc, T)).reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        w_c = tok_w.reshape(B_loc, lp_chunks, T_c).transpose(1, 0, 2)
        b_idx = jnp.arange(B_loc)[:, None]
        t_idx = jnp.arange(T_c)[None, :]

        def _body(carry, inp):
            pg_acc, kl_acc, dw_acc = carry
            hc, yc, oc, rc, ac, wc = inp
            logits = jnp.einsum("btd,vd->btv", hc, w_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, yc[..., None], axis=-1)[..., 0]
            new_lp = tgt - lse

            # Analytical d(loss)/d(new_lp) for clipped GRPO + Schulman low_var_kl
            log_r = jnp.clip(new_lp - oc, -10.0, 10.0)
            ratio = jnp.exp(log_r)
            clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high)
            s1 = ratio * ac
            s2 = clipped * ac
            pg = -jnp.minimum(s1, s2)
            # Active gradient when s1 <= s2 (unclipped branch) and not saturated at clip bounds
            unclipped = (s1 <= s2) & (new_lp - oc > -10.0) & (new_lp - oc < 10.0)
            dpg_dlp = jnp.where(unclipped, -s1, 0.0)

            # Schulman low_var_kl = exp(ref - new_lp) - (ref - new_lp) - 1; d/d(new_lp) = 1 - exp(ref - new_lp)
            diff_kl = rc - new_lp
            raw_kl = jnp.exp(jnp.clip(diff_kl, -10.0, 10.0)) - diff_kl - 1.0
            kl = jnp.clip(raw_kl, 0.0, 20.0)
            dkl_dlp = jnp.where((raw_kl > 0.0) & (raw_kl < 20.0), 1.0 - jnp.exp(jnp.clip(diff_kl, -10.0, 10.0)), 0.0)

            dloss_dlp = (dpg_dlp + kl_beta * dkl_dlp) * wc  # [B_loc, T_c]
            # Since new_lp = logits[y] - lse(logits), d(new_lp)/d(logits) = e_y - softmax(logits)
            probs = jnp.exp(logits - lse[..., None])
            dlogits = -dloss_dlp[..., None] * probs
            dlogits = dlogits.at[b_idx, t_idx, yc].add(dloss_dlp)
            dlogits_bf16 = dlogits.astype(jnp.bfloat16)

            dh_c = jnp.einsum("btv,vd->btd", dlogits_bf16, w_bf16, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            dw_c = jnp.einsum("btv,btd->vd", dlogits_bf16, hc, preferred_element_type=jnp.float32)
            return (pg_acc + jnp.sum(pg * wc), kl_acc + jnp.sum(kl * wc), dw_acc + dw_c), dh_c

        init_carry = (jnp.float32(0.0), jnp.float32(0.0), jnp.zeros((V, D), dtype=jnp.float32))
        (pg_loc, kl_loc, dw_loc), dh_c = jax.lax.scan(_body, init_carry, (h_c, y_c, old_c, ref_c, adv_c, w_c))
        pg_tot = jax.lax.psum(pg_loc, "dp")
        kl_tot = jax.lax.psum(kl_loc, "dp")
        dw_global = jax.lax.psum(dw_loc, "dp")
        dh = dh_c.transpose(1, 0, 2, 3).reshape(B_loc, T, D)
        return (pg_tot + kl_beta * kl_tot, (pg_tot, kl_tot)), (dh, dw_global)

    def _bwd(res, g_out):
        dh, dw_global = res
        g_loss, _ = g_out
        return (dh * g_loss).astype(jnp.bfloat16), (dw_global * g_loss).astype(jnp.bfloat16), None, None, None, None, None

    local_grpo.defvjp(_fwd, _bwd)
    return jax.shard_map(
        local_grpo,
        mesh=mesh,
        in_specs=(
            P("dp", None, None),
            P(None, None),
            P("dp", None),
            P("dp", None),
            P("dp", None),
            P("dp"),
            P("dp", None),
        ),
        out_specs=(P(), (P(), P())),
        check_vma=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_mode", type=str, default="csp", choices=["csp", "sudoku"], help="Stage 4 non-Sudoku CSP or Stage 5 Sudoku-specific GRPO")
    parser.add_argument("--init_from", type=str, required=True)
    parser.add_argument("--ref_ckpt", type=str, default="", help="Optional separate frozen reference checkpoint (defaults to --init_from)")
    parser.add_argument("--step_offset", type=int, default=0, help="Step offset when continuing Stage 4 GRPO")
    parser.add_argument("--out_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/checkpoints/stage4_grpo"))
    parser.add_argument("--log_file", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/logs/stage4_grpo.jsonl"))
    parser.add_argument("--grpo_steps", type=int, default=180)
    parser.add_argument("--prompts_per_step", type=int, default=32)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--train_per_device_batch", type=int, default=4)
    parser.add_argument("--train_seq_len", type=int, default=1792)
    parser.add_argument("--prefill_len", type=int, default=1536)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--lp_chunks", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--lr", type=float, default=3.0e-6)
    parser.add_argument("--kl_beta", type=float, default=0.08)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--clip_eps_high", type=float, default=0.28)
    parser.add_argument("--ref_refresh_every", type=int, default=0)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--eval_every", type=int, default=15)
    parser.add_argument("--save_every", type=int, default=30)
    parser.add_argument("--max_hours", type=float, default=5.0)
    parser.add_argument("--remat", action="store_true")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--wandb_project", type=str, default="gemma3-270m-maxtext-tunix")
    parser.add_argument("--wandb_group", type=str, default="gemma3-270m-maxtext-tunix-v5e8")
    parser.add_argument("--wandb_dir", type=str, default=os.path.expanduser("~/data/sudoku_gemma3_270m_maxtext_tunix/wandb"))
    args = parser.parse_args()

    out_dir = os.path.abspath(os.path.expanduser(args.out_dir))
    log_file = os.path.abspath(os.path.expanduser(args.log_file))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    n_devices = len(jax.devices())
    dp_mesh = make_tunix_mesh()
    dp_batch_2d = shd.NamedSharding(dp_mesh, P("dp", None))
    dp_batch_1d = shd.NamedSharding(dp_mesh, P("dp"))

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    tok = MiniAgentTokenizer()

    global_rollout_batch = args.prompts_per_step * args.group_size
    global_train_batch = args.train_per_device_batch * n_devices

    stage_tag = "stage5_grpo_sudoku" if args.env_mode == "sudoku" else "stage4_grpo"
    heldout_sigs = _build_heldout_sudoku_signatures() if args.env_mode == "sudoku" else None

    print(
        f"=== Tunix {stage_tag} ({args.env_mode.upper()} GRPO RL, chips={n_devices}) ===\n"
        f"  global_rollout_B={global_rollout_batch} ({args.prompts_per_step}x{args.group_size}), "
        f"global_train_B={global_train_batch} ({args.train_per_device_batch}/chip), "
        f"T={args.train_seq_len}, P={args.prefill_len}, G={args.max_new_tokens}, "
        f"lr={args.lr}, kl_beta={args.kl_beta}, ref_refresh={args.ref_refresh_every}, max_hours={args.max_hours}",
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
                config={**vars(args), "n_devices": n_devices, "framework": "tunix-0.1.5"},
            )
            print(f"[W&B] Stage 4 GRPO URL: {wb_run.url}", flush=True)
        except Exception as e:
            print(f"[W&B] Init warning: {e}", flush=True)

    # Replicated 8-way DP policy (FP32 master params) and frozen SFT reference (BF16)
    ref_path = args.ref_ckpt if args.ref_ckpt else args.init_from
    policy, _ = load_tunix_model(args.init_from, dp_mesh, param_dtype=jnp.float32, remat=args.remat)
    ref_model, _ = load_tunix_model(ref_path, dp_mesh, param_dtype=jnp.bfloat16, remat=False)
    ref_graphdef, ref_state = nnx.split(ref_model, nnx.Param)

    rollout = TunixBatchedRollout(
        dp_mesh=dp_mesh,
        batch_size=min(256, global_rollout_batch),
        prefill_len=args.prefill_len,
        max_new_tokens=args.max_new_tokens,
        eos_ids=(tok.eot_id, tok.im_end_id),
        pad_id=tok.pad_id,
        small_batch_size=64,
    )

    warmup_steps = min(max(1, args.grpo_steps - 1), min(10, max(5, int(0.05 * args.grpo_steps))))
    lr_schedule = optax.warmup_cosine_decay_schedule(
        init_value=args.lr / max(1, warmup_steps),
        peak_value=args.lr,
        warmup_steps=warmup_steps,
        decay_steps=args.grpo_steps,
        end_value=args.lr * 0.2,
    )
    opt_tx = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(learning_rate=lr_schedule, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.01),
    )
    with jax.set_mesh(dp_mesh):
        rl_opt = nnx.Optimizer(policy, opt_tx, wrt=nnx.Param)

    compute_logps = make_sharded_chunked_logps(dp_mesh, lp_chunks=args.lp_chunks)
    sharded_grpo = make_sharded_fused_grpo_loss(
        dp_mesh,
        lp_chunks=args.lp_chunks,
        clip_eps=args.clip_eps,
        clip_eps_high=args.clip_eps_high,
        kl_beta=args.kl_beta,
    )

    @jax.jit
    def compute_mb_grad(model_gdef, model_state, xb, yb, old_lp, ref_lp, adv, tok_w):
        def _loss(st):
            m = nnx.merge(model_gdef, st)
            B, T = xb.shape
            positions = jnp.broadcast_to(jnp.arange(T, dtype=jnp.int32)[None, :], (B, T))
            attn_mask = tunix_sft_utils.make_causal_attn_mask(jnp.ones((B, T), dtype=jnp.bool_))
            hidden = forward_hidden_tunix(m, xb, positions, attn_mask, compute_dtype=jnp.bfloat16)
            w_emb = m.embedder.input_embedding[...].astype(jnp.bfloat16)
            loss, (pg_l, kl_l) = sharded_grpo(hidden, w_emb, yb, old_lp, ref_lp, adv, tok_w)
            return loss, {"pg_loss": pg_l, "kl": kl_l}

        (_, aux), grads = jax.value_and_grad(_loss, has_aux=True)(model_state)
        return grads, aux

    @functools.partial(jax.jit, donate_argnums=(1, 3))
    def apply_accum_grads(model_gdef, model_state, opt_gdef, opt_state, total_grads):
        m = nnx.merge(model_gdef, model_state)
        opt = nnx.merge(opt_gdef, opt_state)
        gn = optax.global_norm(total_grads)
        opt.update(m, total_grads)
        return nnx.state(m, nnx.Param), nnx.state(opt), gn

    if args.env_mode == "sudoku":
        step_plan = [
            "sudoku_4x4", "sudoku_4x4", "sudoku_4x4",
            "sudoku_6x6", "sudoku_6x6", "sudoku_6x6", "sudoku_6x6", "sudoku_6x6",
            "sudoku_9x9_easy", "sudoku_9x9_easy", "sudoku_9x9_easy", "sudoku_9x9_easy",
            "sudoku_9x9_med", "sudoku_9x9_med", "sudoku_9x9_med", "sudoku_9x9_med",
        ]
        val_specs = []
        for k in range(40):
            val_specs.append({"family": "sudoku_4x4", "seed": 600_000_000 + k})
        for k in range(40):
            val_specs.append({"family": "sudoku_6x6", "seed": 610_000_000 + k})
        for k in range(32):
            val_specs.append({"family": "sudoku_9x9_easy", "seed": 620_000_000 + k})
        for k in range(48):
            val_specs.append({"family": "sudoku_9x9_med", "seed": 630_000_000 + k})
        train_seed_lo, train_seed_hi = 500_000_000, 590_000_000
    else:
        step_plan = [
            "grid_set_ops", "grid_set_ops", "grid_set_ops", "grid_set_ops",
            "grid_set_ops_sparse", "grid_set_ops_sparse", "grid_set_ops_sparse", "grid_set_ops_sparse",
            "futoshiki", "futoshiki",
            "kenken", "kenken",
            "graph_coloring", "graph_coloring",
            "skyscrapers",
            "minesweeper",
        ]
        val_specs = []
        for k in range(32):
            val_specs.append({"family": "grid_set_ops", "seed": 90_000_000 + k, "difficulty": "medium"})
        for k in range(32):
            val_specs.append({"family": "grid_set_ops_sparse", "seed": 96_000_000 + k, "difficulty": "medium"})
        for k in range(24):
            val_specs.append({"family": "futoshiki", "seed": 91_000_000 + k, "difficulty": "medium"})
        for k in range(24):
            val_specs.append({"family": "kenken", "seed": 92_000_000 + k, "difficulty": "medium"})
        for k in range(24):
            val_specs.append({"family": "graph_coloring", "seed": 93_000_000 + k, "difficulty": "medium"})
        for k in range(12):
            val_specs.append({"family": "skyscrapers", "seed": 94_000_000 + k, "difficulty": "medium"})
        for k in range(12):
            val_specs.append({"family": "minesweeper", "seed": 95_000_000 + k, "difficulty": "medium"})
        train_seed_lo, train_seed_hi = 10_000_000, 80_000_000

    def run_val_eval(step_num: int) -> Tuple[float, float]:
        rollout.sync_weights_from(policy)
        _, v_rews, v_infos = run_csp_rollouts(
            rollout, tok, val_specs, max_new_tokens=args.max_new_tokens, temperature=0.0, heldout_sigs=heldout_sigs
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

    best_val_acc, best_val_r = run_val_eval(args.step_offset)
    save_tunix_ckpt(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": args.step_offset, "val_acc": round(best_val_acc, 4), "val_r": round(best_val_r, 4)})

    t_start = time.time()
    reward_hist: List[float] = []
    last_step = args.step_offset

    for step in range(args.grpo_steps):
        gstep = args.step_offset + step + 1
        last_step = gstep
        if args.ref_refresh_every > 0 and step > 0 and step % args.ref_refresh_every == 0:
            ref_state = jax.tree.map(lambda x: jnp.asarray(x, dtype=jnp.bfloat16), nnx.state(policy, nnx.Param))
            print(f"[{stage_tag}] Step {step}: Refreshed ref_model anchor.", flush=True)

        t_step = time.time()
        all_specs = [
            {
                "family": step_plan[i % len(step_plan)],
                "seed": rng.randint(train_seed_lo, train_seed_hi),
                "difficulty": rng.choice(["easy", "medium"]),
            }
            for i in range(args.prompts_per_step)
        ]
        expanded = [sp for sp in all_specs for _ in range(args.group_size)]

        rollout.sync_weights_from(policy)
        states, rewards, infos = run_csp_rollouts(
            rollout, tok, expanded, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p, heldout_sigs=heldout_sigs
        )
        t_rollout = time.time() - t_step

        r_arr = np.array(rewards, dtype=np.float32).reshape(args.prompts_per_step, args.group_size)
        c_arr = np.array([float(inf["correct"]) for inf in infos], dtype=np.float32).reshape(args.prompts_per_step, args.group_size)
        adv_mat = np.zeros_like(r_arr, dtype=np.float32)
        mixed_groups = 0
        for p_idx in range(args.prompts_per_step):
            gc = c_arr[p_idx]
            gr = r_arr[p_idx]
            if (gc.max() >= 0.5 and gc.min() < 0.5) or (float(gr.std()) > 0.12):
                mixed_groups += 1
                score = gc + 0.25 * gr if (gc.max() >= 0.5 and gc.min() < 0.5) else gr
                mu, sd = float(score.mean()), float(score.std())
                if sd > 1e-4:
                    adv_mat[p_idx] = np.clip((score - mu) / (sd + 1e-4), -1.5, 1.5)

        xs, ys, ms, advs = [], [], [], []
        for st, adv in zip(states, adv_mat.reshape(-1)):
            if abs(float(adv)) < 1e-5:
                continue
            built = build_trajectory_tensor(tok, st, max_seq_len=args.train_seq_len)
            if built is None:
                continue
            xs.append(built[0])
            ys.append(built[1])
            ms.append(built[2])
            advs.append(float(adv))

        mean_r = float(np.mean(rewards)) if rewards else 0.0
        reward_hist.append(mean_r)
        moving_r = float(np.mean(reward_hist[-20:]))
        n_active = len(xs)

        if n_active < 2:
            print(f"[{stage_tag}] step={step+1:3d}/{args.grpo_steps} | r={mean_r:.3f} | active={n_active} (skipped) | roll={t_rollout:.1f}s", flush=True)
            continue

        n_pad = (-n_active) % global_train_batch
        n_use = n_active + n_pad
        if n_pad > 0:
            zx = np.full(args.train_seq_len, tok.eot_id, dtype=np.int32)
            zy = np.zeros(args.train_seq_len, dtype=np.int32)
            zm = np.zeros(args.train_seq_len, dtype=np.float32)
            for _ in range(n_pad):
                xs.append(zx); ys.append(zy); ms.append(zm); advs.append(0.0)

        X_all = np.stack(xs)
        Y_all = np.stack(ys)
        M_all = np.stack(ms)
        A_all = np.asarray(advs, dtype=np.float32)

        traj_toks = M_all.sum(axis=1)
        traj_active = (traj_toks > 0.5).astype(np.float32)
        W_all = (M_all / np.maximum(traj_toks, 1.0)[:, None]) * traj_active[:, None] / float(n_active)

        with jax.set_mesh(dp_mesh):
            pol_gdef, pol_state = nnx.split(policy, nnx.Param)
            old_lps, ref_lps = [], []
            for i in range(0, n_use, global_train_batch):
                xb = jax.device_put(X_all[i : i + global_train_batch], dp_batch_2d)
                yb = jax.device_put(Y_all[i : i + global_train_batch], dp_batch_2d)
                old_lps.append(np.asarray(jax.device_get(compute_logps(pol_gdef, pol_state, xb, yb))))
                ref_lps.append(np.asarray(jax.device_get(compute_logps(ref_graphdef, ref_state, xb, yb))))
            OLD_LP_all = np.concatenate(old_lps, axis=0)
            REF_LP_all = np.concatenate(ref_lps, axis=0)

            perm = np_rng.permutation(n_use)
            total_grads = None
            total_pg = 0.0
            total_kl = 0.0
            n_mb = n_use // global_train_batch
            for mb in range(n_mb):
                idx = perm[mb * global_train_batch : (mb + 1) * global_train_batch]
                xb = jax.device_put(X_all[idx], dp_batch_2d)
                yb = jax.device_put(Y_all[idx], dp_batch_2d)
                ob = jax.device_put(OLD_LP_all[idx], dp_batch_2d)
                rb = jax.device_put(REF_LP_all[idx], dp_batch_2d)
                ab = jax.device_put(A_all[idx], dp_batch_1d)
                wb = jax.device_put(W_all[idx], dp_batch_2d)
                mb_grads, aux = compute_mb_grad(pol_gdef, pol_state, xb, yb, ob, rb, ab, wb)
                total_grads = mb_grads if total_grads is None else jax.tree.map(jnp.add, total_grads, mb_grads)
                total_pg += float(jax.device_get(aux["pg_loss"]))
                total_kl += float(jax.device_get(aux["kl"]))

            opt_gdef, opt_state = nnx.split(rl_opt)
            new_pol_state, new_opt_state, gn = apply_accum_grads(pol_gdef, pol_state, opt_gdef, opt_state, total_grads)
            nnx.update(policy, new_pol_state)
            nnx.update(rl_opt, new_opt_state)
            last_gn = float(jax.device_get(gn))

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
            f"[{stage_tag}] step={gstep:3d}/{args.step_offset + args.grpo_steps} | r={mean_r:.3f} (ma={moving_r:.3f}) | "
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
                save_tunix_ckpt(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": gstep, "val_acc": round(va, 4), "val_r": round(vr, 4)})
                print(f"[{stage_tag}] Saved new best (val_acc={va*100:.1f}%)", flush=True)

        if (step + 1) % args.save_every == 0:
            save_tunix_ckpt(policy, os.path.join(out_dir, "latest"), meta={"stage": stage_tag, "step": gstep})

        if (time.time() - t_start) / 3600.0 >= args.max_hours:
            print(f"[{stage_tag}] Reached max_hours={args.max_hours:.2f}h at step {step+1}. Stopping cleanly.", flush=True)
            break

    final_acc, final_r = run_val_eval(last_step)
    save_tunix_ckpt(policy, os.path.join(out_dir, "final"), meta={"stage": stage_tag, "step": last_step, "val_acc": round(final_acc, 4), "val_r": round(final_r, 4)})
    if final_acc > best_val_acc or (final_acc == best_val_acc and final_r >= best_val_r):
        save_tunix_ckpt(policy, os.path.join(out_dir, "best"), meta={"stage": stage_tag, "step": last_step, "val_acc": round(final_acc, 4), "val_r": round(final_r, 4)})
    latest_path = os.path.join(out_dir, "latest")
    if os.path.exists(latest_path):
        shutil.rmtree(latest_path, ignore_errors=True)
    print(f"=== Tunix {stage_tag} Complete | best_val_acc={max(best_val_acc, final_acc)*100:.1f}% ===", flush=True)

    if wb_run is not None:
        try:
            wb_run.finish()
        except Exception as e:
            print(f"[W&B] Finish warning (non-fatal): {e}", flush=True)


if __name__ == "__main__":
    main()
