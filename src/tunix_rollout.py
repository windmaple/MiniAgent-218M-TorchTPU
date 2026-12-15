"""Fast 8-chip data-parallel KV-cached JAX rollout engine for Tunix Gemma 3 270M (flax.nnx).

Uses Tunix's native `Gemma3` (`flax.nnx`) with its built-in hybrid 5:1 sliding-window (512) /
global attention KV-cache, running the entire prefill + autoregressive decode loop inside a
single JIT-compiled `jax.lax.fori_loop` sharded across all 8 TPU v5e chips (`dp=8`) with
replicated 536 MB BF16 weights and zero per-token host synchronization.
"""
from typing import Dict, List, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import jax.sharding as shd
import numpy as np
from flax import nnx
from tunix.models.gemma3 import model as tunix_gemma3

from ckpt_bridge import create_tunix_gemma3_270m


def _build_prefill_mask(valid_mask: jax.Array, cache_size: int) -> jax.Array:
    """Build [B, P, cache_size] causal mask for left-padded prefill into cache slots [0..P-1]."""
    B, P = valid_mask.shape
    # Causal over [0..P-1], False for future slots [P..cache_size-1]
    causal = jnp.tril(jnp.ones((P, P), dtype=jnp.bool_))  # [P, P]
    # Key validity: [B, 1, P], Query validity: [B, P, 1]
    prefill_block = causal[None, :, :] & valid_mask[:, None, :]  # [B, P, P]
    if cache_size > P:
        pad_right = jnp.zeros((B, P, cache_size - P), dtype=jnp.bool_)
        return jnp.concatenate([prefill_block, pad_right], axis=-1)
    return prefill_block


def _sample_next_token(
    logits: jax.Array,
    rng_key: jax.Array,
    temperature: jax.Array,
    top_p: jax.Array,
) -> jax.Array:
    """Greedy (temperature <= 0) or nucleus top-p sampling over [B, V] logits."""
    greedy_tok = jnp.argmax(logits, axis=-1).astype(jnp.int32)

    def _do_sample(_):
        scaled = logits.astype(jnp.float32) / jnp.maximum(temperature, 1e-5)
        # Fast top-k=128 pre-filter before top-p sort (massive speedup over sorting 262,144 vocab!)
        top_vals, top_idx = jax.lax.top_k(scaled, 128)
        probs = jax.nn.softmax(top_vals, axis=-1)
        cumsum = jnp.cumsum(probs, axis=-1)
        keep = (cumsum - probs) <= top_p
        # Always keep rank-0 token
        keep = keep.at[:, 0].set(True)
        masked_probs = jnp.where(keep, probs, 0.0)
        masked_probs = masked_probs / jnp.maximum(jnp.sum(masked_probs, axis=-1, keepdims=True), 1e-8)
        sampled_pos = jax.random.categorical(rng_key, jnp.log(jnp.maximum(masked_probs, 1e-12)), axis=-1)
        return jnp.take_along_axis(top_idx, sampled_pos[:, None], axis=-1)[:, 0].astype(jnp.int32)

    return jax.lax.cond(temperature > 0.0, _do_sample, lambda _: greedy_tok, operand=None)


class TunixBatchedRollout:
    """8-chip data-parallel KV-cached generator for Tunix Gemma 3 270M."""

    def __init__(
        self,
        dp_mesh: jax.sharding.Mesh,
        batch_size: int = 128,
        prefill_len: int = 1536,
        max_new_tokens: int = 256,
        eos_ids: Sequence[int] = (1, 106),
        pad_id: int = 0,
        small_batch_size: Optional[int] = 32,
    ):
        self.mesh = dp_mesh
        self.n_devices = dp_mesh.size
        assert batch_size % self.n_devices == 0, f"batch_size={batch_size} must be divisible by {self.n_devices}"
        self.batch_size = batch_size
        self.small_batch_size = small_batch_size if (small_batch_size and small_batch_size % self.n_devices == 0) else None
        self.prefill_len = prefill_len
        self.max_new_tokens = max_new_tokens
        self.cache_size = prefill_len + max_new_tokens
        self.eos_ids = tuple(int(x) for x in eos_ids)
        self.pad_id = int(pad_id)

        # Replicated BF16 inference copy of Tunix Gemma 3 270M (only ~536 MB per chip!)
        self.infer_model = create_tunix_gemma3_270m(
            dp_mesh, param_dtype=jnp.bfloat16, remat=False, replicated=True, seed=0
        )
        self._graphdef = nnx.graphdef(self.infer_model)
        self._rep_sharding = shd.NamedSharding(dp_mesh, shd.PartitionSpec())
        self._dp_sharding_2d = shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp", None))
        self._dp_sharding_1d = shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp"))
        self._eos_arr = jnp.asarray(self.eos_ids, dtype=jnp.int32)
        self._rng = jax.random.PRNGKey(2026)

        self._compiled: Dict[Tuple[int, int], any] = {}

    def sync_weights_from(self, train_model: tunix_gemma3.Gemma3) -> None:
        """All-gather FSDP-sharded training weights into replicated BF16 inference weights."""
        src_state = nnx.state(train_model, nnx.Param)
        rep_state = jax.tree.map(
            lambda x: jax.device_put(jnp.asarray(x, dtype=jnp.bfloat16), self._rep_sharding),
            src_state,
        )
        nnx.update(self.infer_model, rep_state)

    def _get_compiled_generate(self, B: int, max_new: int):
        key = (B, max_new)
        if key in self._compiled:
            return self._compiled[key]

        graphdef = self._graphdef
        P = self.prefill_len
        cache_size = P + max_new
        n_layers = 18
        n_kv_heads = 1
        head_dim = 256
        eos_arr = self._eos_arr
        pad_id = self.pad_id
        dp_mesh = self.mesh

        @jax.jit
        def _run_batch(params_state, prompt_ids, valid_mask, positions, temperature, top_p, rng_key):
            # Shard inputs across dp axis; weights are replicated
            prompt_ids = jax.lax.with_sharding_constraint(prompt_ids, shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp", None)))
            valid_mask = jax.lax.with_sharding_constraint(valid_mask, shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp", None)))
            positions = jax.lax.with_sharding_constraint(positions, shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp", None)))

            model = nnx.merge(graphdef, params_state)

            # Initialize Tunix Gemma3 KV-cache sharded on batch ("dp")
            kv_shd = shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp", None, None, None))
            idx_shd = shd.NamedSharding(dp_mesh, shd.PartitionSpec("dp"))
            cache = {
                f"layer_{i}": {
                    "k": jax.lax.with_sharding_constraint(jnp.zeros((B, cache_size, n_kv_heads, head_dim), dtype=jnp.bfloat16), kv_shd),
                    "v": jax.lax.with_sharding_constraint(jnp.zeros((B, cache_size, n_kv_heads, head_dim), dtype=jnp.bfloat16), kv_shd),
                    "end_index": jax.lax.with_sharding_constraint(jnp.zeros((B,), dtype=jnp.int32), idx_shd),
                }
                for i in range(n_layers)
            }

            # Prefill prompt [B, P] -> populate cache[0..P-1], extract last-token logits
            prefill_attn_mask = _build_prefill_mask(valid_mask, cache_size)
            logits_p, cache = model(prompt_ids, positions, cache, prefill_attn_mask)
            last_logits = logits_p[:, -1, :]  # [B, V]

            # Next position for each row = last valid prompt position + 1
            cur_pos = positions[:, -1] + 1  # [B]
            # Full valid key mask across cache [B, cache_size]
            cache_valid = jnp.concatenate([valid_mask, jnp.zeros((B, max_new), dtype=jnp.bool_)], axis=-1)

            rng_key, k0 = jax.random.split(rng_key)
            first_tok = _sample_next_token(last_logits, k0, temperature, top_p)
            out_tokens = jnp.full((B, max_new), pad_id, dtype=jnp.int32).at[:, 0].set(first_tok)
            done = jnp.any(first_tok[:, None] == eos_arr[None, :], axis=-1)  # [B]

            def _decode_step(step_idx, carry):
                prev_tok, cur_cache, c_valid, pos_vec, out_buf, is_done, key_in = carry
                cache_slot = P + step_idx - 1  # Slot where prev_tok gets written!
                c_valid = c_valid.at[:, cache_slot].set(True)
                step_mask = c_valid[:, None, :]  # [B, 1, cache_size]
                step_logits, next_cache = model(prev_tok[:, None], pos_vec[:, None], cur_cache, step_mask)
                key_out, k_step = jax.random.split(key_in)
                nxt = _sample_next_token(step_logits[:, 0, :], k_step, temperature, top_p)
                nxt = jnp.where(is_done, pad_id, nxt)
                out_buf = out_buf.at[:, step_idx].set(nxt)
                hit_eos = jnp.any(nxt[:, None] == eos_arr[None, :], axis=-1)
                is_done = is_done | hit_eos
                return (nxt, next_cache, c_valid, pos_vec + 1, out_buf, is_done, key_out)

            if max_new > 1:
                init_carry = (first_tok, cache, cache_valid, cur_pos, out_tokens, done, rng_key)
                _, _, _, _, out_tokens, _, _ = jax.lax.fori_loop(1, max_new, _decode_step, init_carry)

            return out_tokens

        self._compiled[key] = _run_batch
        return _run_batch

    def generate_many(
        self,
        prompts: List[List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> List[List[int]]:
        """Generate completions for an arbitrary list of tokenized prompts across all 8 TPU chips."""
        if not prompts:
            return []
        max_new = min(max_new_tokens or self.max_new_tokens, self.max_new_tokens)
        P = self.prefill_len
        params_state = nnx.state(self.infer_model, nnx.Param)
        results: List[List[int]] = []

        idx = 0
        total = len(prompts)
        while idx < total:
            rem = total - idx
            if self.small_batch_size is not None and rem <= self.small_batch_size:
                B = self.small_batch_size
            else:
                B = self.batch_size
            chunk = prompts[idx : idx + B]
            n_real = len(chunk)
            idx += n_real

            # Left-pad prompts into [B, P] with exact contiguous 0..L-1 positions on valid tokens
            p_ids = np.full((B, P), self.pad_id, dtype=np.int32)
            v_mask = np.zeros((B, P), dtype=np.bool_)
            pos_arr = np.zeros((B, P), dtype=np.int32)
            for i, seq in enumerate(chunk):
                if len(seq) > P:
                    seq = seq[-P:]
                L = len(seq)
                if L > 0:
                    start = P - L
                    p_ids[i, start:] = seq
                    v_mask[i, start:] = True
                    pos_arr[i, start:] = np.arange(L, dtype=np.int32)
            # Dummy valid token on padded rows to keep softmax finite
            for i in range(n_real, B):
                v_mask[i, -1] = True

            self._rng, k_call = jax.random.split(self._rng)
            fn = self._get_compiled_generate(B, max_new)
            out_jax = fn(
                params_state,
                jax.device_put(p_ids, self._dp_sharding_2d),
                jax.device_put(v_mask, self._dp_sharding_2d),
                jax.device_put(pos_arr, self._dp_sharding_2d),
                jnp.asarray(float(temperature), dtype=jnp.float32),
                jnp.asarray(float(top_p), dtype=jnp.float32),
                k_call,
            )
            out_np = np.asarray(jax.device_get(out_jax))
            eos_set = set(self.eos_ids)
            for i in range(n_real):
                seq_out = out_np[i].tolist()
                # Trim at first EOS (inclusive, matching TorchTPU convention for truncation check)
                trimmed = []
                for t in seq_out:
                    trimmed.append(int(t))
                    if t in eos_set:
                        break
                results.append(trimmed)

        return results
