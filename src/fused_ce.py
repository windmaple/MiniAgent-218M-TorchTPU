"""Fused shard_map + custom_vjp chunked Cross-Entropy + z-loss kernel (JAX, zero one_hot).

Computes exact cross-entropy + z-loss over large vocabularies (262,144 Gemma 3 vocab)
without ever materializing [B, T, V] one-hot tensors or holding multiple logit chunks in HBM.
Accumulates per-chunk embedding gradients locally on each TPU chip inside `jax.lax.scan`,
performing a single `jax.lax.psum` across the data-parallel axis after the scan.
"""
import functools
from typing import Callable

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P


def make_sharded_fused_ce(
    mesh: jax.sharding.Mesh,
    data_axis: str = "data",
    num_chunks: int = 8,
    z_loss_w: float = 1e-4,
) -> Callable[[jax.Array, jax.Array, jax.Array], jax.Array]:
    """Build a shard_map-wrapped fused chunked CE + z-loss function.

    Args:
      mesh: JAX device mesh containing `data_axis`.
      data_axis: Mesh axis name along which batch dimension `B` is sharded.
      num_chunks: Number of chunks along sequence dimension `T` (`T % num_chunks == 0`).
      z_loss_w: Auxiliary z-loss weight (`z_loss_w * logsumexp(logits)^2`).

    Returns:
      Callable `(h_bf16 [B, T, D], w_bf16 [V, D], y [B, T]) -> scalar loss`.
      Tokens with `y == -100` are strictly masked out.
    """

    @functools.partial(jax.custom_vjp)
    def local_ce(h_bf16: jax.Array, w_bf16: jax.Array, y: jax.Array) -> jax.Array:
        B_loc, T, D = h_bf16.shape
        T_c = T // num_chunks
        h_c = h_bf16.reshape(B_loc, num_chunks, T_c, D).transpose(1, 0, 2, 3)
        y_c = y.reshape(B_loc, num_chunks, T_c).transpose(1, 0, 2)

        def _fwd_body(carry, inp):
            loss_acc, cnt_acc = carry
            hc, yc = inp
            valid = (yc != -100).astype(jnp.float32)
            safe_y = jnp.where(yc != -100, yc, 0)
            logits = jnp.einsum("btd,vd->btv", hc, w_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, safe_y[..., None], axis=-1)[..., 0]
            ce = (lse - tgt + z_loss_w * jnp.square(lse)) * valid
            return (loss_acc + jnp.sum(ce), cnt_acc + jnp.sum(valid)), None

        (loss_sum, cnt), _ = jax.lax.scan(
            _fwd_body, (jnp.float32(0.0), jnp.float32(0.0)), (h_c, y_c)
        )
        tot_loss = jax.lax.psum(loss_sum, data_axis)
        tot_cnt = jax.lax.psum(cnt, data_axis)
        return tot_loss / jnp.maximum(tot_cnt, 1.0)

    def _fwd(h_bf16: jax.Array, w_bf16: jax.Array, y: jax.Array):
        B_loc, T, D = h_bf16.shape
        V = w_bf16.shape[0]
        T_c = T // num_chunks
        h_c = h_bf16.reshape(B_loc, num_chunks, T_c, D).transpose(1, 0, 2, 3)
        y_c = y.reshape(B_loc, num_chunks, T_c).transpose(1, 0, 2)
        b_idx = jnp.arange(B_loc)[:, None]
        t_idx = jnp.arange(T_c)[None, :]

        def _body(carry, inp):
            loss_acc, cnt_acc, dw_acc = carry
            hc, yc = inp
            valid = (yc != -100).astype(jnp.float32)
            safe_y = jnp.where(yc != -100, yc, 0)
            logits = jnp.einsum("btd,vd->btv", hc, w_bf16, preferred_element_type=jnp.float32)
            lse = jax.nn.logsumexp(logits, axis=-1)
            tgt = jnp.take_along_axis(logits, safe_y[..., None], axis=-1)[..., 0]
            ce = (lse - tgt + z_loss_w * jnp.square(lse)) * valid
            probs = jnp.exp(logits - lse[..., None])
            dlogits = probs * (1.0 + 2.0 * z_loss_w * lse[..., None])
            dlogits = dlogits.at[b_idx, t_idx, safe_y].add(-1.0)
            dlogits = (dlogits * valid[..., None]).astype(jnp.bfloat16)
            dh_c = jnp.einsum("btv,vd->btd", dlogits, w_bf16, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
            dw_c = jnp.einsum("btv,btd->vd", dlogits, hc, preferred_element_type=jnp.float32)
            return (loss_acc + jnp.sum(ce), cnt_acc + jnp.sum(valid), dw_acc + dw_c), dh_c

        init_carry = (jnp.float32(0.0), jnp.float32(0.0), jnp.zeros((V, D), dtype=jnp.float32))
        (loss_sum, cnt, dw_local), dh_c = jax.lax.scan(_body, init_carry, (h_c, y_c))
        tot_loss = jax.lax.psum(loss_sum, data_axis)
        tot_cnt = jax.lax.psum(cnt, data_axis)
        dw_global = jax.lax.psum(dw_local, data_axis)
        denom = jnp.maximum(tot_cnt, 1.0)
        dh = dh_c.transpose(1, 0, 2, 3).reshape(B_loc, T, D)
        return tot_loss / denom, (dh, dw_global, denom)

    def _bwd(res, g):
        dh, dw_global, denom = res
        scale = (g / denom).astype(jnp.float32)
        return (dh * scale).astype(jnp.bfloat16), (dw_global * scale).astype(jnp.bfloat16), None

    local_ce.defvjp(_fwd, _bwd)

    return jax.shard_map(
        local_ce,
        mesh=mesh,
        in_specs=(P(data_axis, None, None), P(None, None), P(data_axis, None)),
        out_specs=P(),
        check_vma=False,
    )
