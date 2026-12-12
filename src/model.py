import math
import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig


class Gemma3RMSNorm(nn.Module):
    """Exact Gemma 3 RMSNorm: output = norm(x.float()) * (1.0 + weight.float()), weight init to 0."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * (1.0 + self.weight.float())).to(orig_dtype)


RMSNorm = Gemma3RMSNorm


def precompute_rope(max_seq_len: int, head_dim: int, base: float = 1000000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D/2] or [B, 1, T, D/2]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def build_sliding_causal_mask(max_seq_len: int, sliding_window: int) -> torch.Tensor:
    """Build [1, 1, T, T] additive causal sliding-window mask (0.0 allowed, -1e9 masked)."""
    q = torch.arange(max_seq_len).unsqueeze(1)
    k = torch.arange(max_seq_len).unsqueeze(0)
    allowed = (k <= q) & ((q - k) < sliding_window)
    mask = torch.where(allowed, 0.0, -1e9).to(torch.bfloat16)
    return mask.unsqueeze(0).unsqueeze(0)


class Gemma3Block(nn.Module):
    """Exact Gemma 3 DecoderLayer: 4 RMSNorms, QK-Norm, MQA/GQA (head_dim=256), GeGLU (gelu_pytorch_tanh)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_sliding = cfg.is_sliding_layer(layer_idx)
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.attn_dim = cfg.n_heads * cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.attn_scale = float(cfg.query_pre_attn_scalar) ** -0.5

        self.input_layernorm = Gemma3RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_model, self.attn_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.attn_dim, cfg.d_model, bias=False)
        self.q_norm = Gemma3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Gemma3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.post_attention_layernorm = Gemma3RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

        self.pre_feedforward_layernorm = Gemma3RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.post_feedforward_layernorm = Gemma3RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)

    def _expand_kv(self, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.n_rep == 1:
            return k, v
        B, KV, S, D = k.shape
        k = k[:, :, None, :, :].expand(B, KV, self.n_rep, S, D).reshape(B, self.n_heads, S, D)
        v = v[:, :, None, :, :].expand(B, KV, self.n_rep, S, D).reshape(B, self.n_heads, S, D)
        return k, v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k, v = self._expand_kv(k, v)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.attn_scale)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask.to(q.dtype), is_causal=False, scale=self.attn_scale)

        y = y.transpose(1, 2).contiguous().view(B, T, self.attn_dim)
        x = x + self.post_attention_layernorm(self.o_proj(y))

        h2 = self.pre_feedforward_layernorm(x)
        mlp_out = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        x = x + self.post_feedforward_layernorm(mlp_out)
        return x

    def forward_decode(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k_new = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_new = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k_new = apply_rope(k_new, cos, sin)

        idx = cache_pos.view(1, 1, T, 1).expand(B, self.n_kv_heads, T, self.head_dim)
        k_cache = k_cache.scatter(2, idx, k_new.to(k_cache.dtype))
        v_cache = v_cache.scatter(2, idx, v_new.to(v_cache.dtype))

        k_full, v_full = self._expand_kv(k_cache, v_cache)
        y = F.scaled_dot_product_attention(
            q, k_full, v_full, attn_mask=attn_mask.to(q.dtype), is_causal=False, scale=self.attn_scale
        )
        y = y.transpose(1, 2).contiguous().view(B, T, self.attn_dim)
        x = x + self.post_attention_layernorm(self.o_proj(y))

        h2 = self.pre_feedforward_layernorm(x)
        mlp_out = self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        x = x + self.post_feedforward_layernorm(mlp_out)
        return x, k_cache, v_cache


TransformerBlock = Gemma3Block


def _proj_dtype(x: torch.Tensor) -> torch.dtype:
    if x.device.type == "tpu":
        return torch.bfloat16
    return x.dtype


@torch.no_grad()
def lp_one_chunk(
    h_3d: torch.Tensor,
    t_2d: torch.Tensor,
    c_idx: torch.Tensor,
    w_proj: torch.Tensor,
    lp_2d: torch.Tensor,
) -> None:
    """Single-chunk compiled per-token logprob extraction for low-HBM GRPO old/ref LP passes."""
    xc = h_3d[c_idx]
    tc = t_2d[c_idx]
    logits = F.linear(xc, w_proj).float()
    lse = torch.logsumexp(logits, dim=-1)
    tgt_logits = logits.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
    lp_2d[c_idx] = tgt_logits - lse


@torch.no_grad()
def ce_one_chunk_eval(
    h_3d: torch.Tensor,
    t_2d: torch.Tensor,
    m_2d: torch.Tensor,
    c_idx: torch.Tensor,
    w_proj: torch.Tensor,
    ce_acc: torch.Tensor,
) -> None:
    """Single-chunk compiled CE forward loss for low-HBM validation."""
    xc = h_3d[c_idx]
    tc = t_2d[c_idx]
    mc = m_2d[c_idx]
    logits = F.linear(xc, w_proj).float()
    lse = torch.logsumexp(logits, dim=-1)
    safe_tc = tc.clamp(min=0)
    tgt_logits = logits.gather(-1, safe_tc.unsqueeze(-1)).squeeze(-1)
    ce_acc.add_(((lse - tgt_logits) * mc.float()).sum())


@torch.no_grad()
def ce_one_chunk_fwd_bwd(
    h_3d: torch.Tensor,
    t_2d: torch.Tensor,
    m_2d: torch.Tensor,
    c_idx: torch.Tensor,
    w_proj: torch.Tensor,
    w_grad: torch.Tensor,
    dx_3d: torch.Tensor,
    loss_acc: torch.Tensor,
    inv_n_scaled: torch.Tensor,
    z_loss_weight: float = 1e-4,
) -> None:
    """Single-chunk compiled CE + Z-loss forward & analytical backward (indexed by static TPU scalar c_idx).

    Compiling ONE chunk and looping over pre-allocated TPU scalar indices in Python guarantees XLA
    never overlaps multiple [N_c, 262144] float32 logit chunks in HBM and donates w_grad in-place
    (7x faster & 3.6 GiB lower HBM than unrolled multi-chunk graphs on 16 GiB TPU v5e chips!).
    """
    xc = h_3d[c_idx]
    tc = t_2d[c_idx]
    mc = m_2d[c_idx]
    logits = F.linear(xc, w_proj).float()
    lse = torch.logsumexp(logits, dim=-1)
    safe_tc = tc.clamp(min=0)
    tgt_logits = logits.gather(-1, safe_tc.unsqueeze(-1)).squeeze(-1)
    mcf = mc.float()
    ce_s = ((lse - tgt_logits) * mcf).sum()
    if z_loss_weight > 0.0:
        z_s = (lse.pow(2) * mcf).sum()
        loss_acc.add_((ce_s + z_loss_weight * z_s) * inv_n_scaled)
        probs = torch.exp(logits - lse.unsqueeze(-1))
        dlogits = probs * (1.0 + 2.0 * z_loss_weight * lse).unsqueeze(-1)
    else:
        loss_acc.add_(ce_s * inv_n_scaled)
        dlogits = torch.exp(logits - lse.unsqueeze(-1))
    one_hot_neg = -torch.ones((xc.size(0), 1), device=xc.device, dtype=torch.float32)
    dlogits = dlogits.scatter_add(-1, safe_tc.unsqueeze(-1), one_hot_neg)
    dlogits_proj = (dlogits * (mcf * inv_n_scaled).unsqueeze(-1)).to(xc.dtype)
    dx_3d[c_idx] = (dlogits_proj @ w_proj).to(dx_3d.dtype)
    w_grad.add_((dlogits_proj.T @ xc).to(w_grad.dtype))


@torch.no_grad()
def grpo_one_chunk_fwd_bwd(
    h_3d: torch.Tensor,
    t_2d: torch.Tensor,
    old_2d: torch.Tensor,
    ref_2d: torch.Tensor,
    adv_2d: torch.Tensor,
    w_2d: torch.Tensor,
    c_idx: torch.Tensor,
    w_proj: torch.Tensor,
    w_grad: torch.Tensor,
    dx_3d: torch.Tensor,
    pg_acc: torch.Tensor,
    kl_acc: torch.Tensor,
    clip_eps: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.06,
) -> None:
    """Single-chunk compiled GRPO policy + Schulman k3 KL forward & analytical backward."""
    xc = h_3d[c_idx]
    tc = t_2d[c_idx]
    old_c = old_2d[c_idx]
    ref_c = ref_2d[c_idx]
    adv_c = adv_2d[c_idx]
    wc = w_2d[c_idx]

    logits = F.linear(xc, w_proj).float()
    lse = torch.logsumexp(logits, dim=-1)
    tgt_logits = logits.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
    new_lp_c = tgt_logits - lse

    lr_raw = new_lp_c - old_c
    lr_in = ((lr_raw > -10.0) & (lr_raw < 10.0)).float()
    ratio = torch.exp(lr_raw.clamp(-10.0, 10.0))
    surr1 = ratio * adv_c
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high) * adv_c
    pg_tok = -torch.minimum(surr1, surr2)
    dpg_dlp = torch.where(surr1 <= surr2, -surr1, torch.zeros_like(surr1)) * lr_in

    kl_raw = ref_c - new_lp_c
    kl_in = ((kl_raw > -3.0) & (kl_raw < 3.0)).float()
    kl_diff = kl_raw.clamp(-3.0, 3.0)
    exp_kl = torch.exp(kl_diff)
    kl_tok = exp_kl - kl_diff - 1.0
    dkl_dlp = (1.0 - exp_kl) * kl_in

    pg_acc.add_((pg_tok * wc).sum())
    kl_acc.add_((kl_tok * wc).sum())

    g_lp = wc * (dpg_dlp + kl_beta * dkl_dlp)
    probs = torch.exp(logits - lse.unsqueeze(-1))
    dlogits = -g_lp.unsqueeze(-1) * probs
    dlogits = dlogits.scatter_add(-1, tc.unsqueeze(-1), g_lp.unsqueeze(-1))
    dlogits_proj = dlogits.to(xc.dtype)
    dx_3d[c_idx] = (dlogits_proj @ w_proj).to(dx_3d.dtype)
    w_grad.add_((dlogits_proj.T @ xc).to(w_grad.dtype))


@torch.no_grad()
def chunked_ce_loss_and_grads(
    x: torch.Tensor,
    w: torch.Tensor,
    w_grad: torch.Tensor,
    targets: torch.Tensor,
    chunks: int,
    z_loss_weight: float = 1e-4,
    grad_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-recompute, graph-break-free chunked Cross-Entropy + Z-loss forward & analytical backward.

    Critical for Gemma 3 270M's 262,144 vocabulary: XLA never retains more than one chunk of
    [N_chunk, V] float32 logits in HBM while accumulating dW directly into w_grad and returning (scaled_loss, dX).
    """
    p_dtype = _proj_dtype(x)
    x_flat = x.reshape(-1, x.size(-1)).to(p_dtype)
    t_flat = targets.reshape(-1)
    valid_mask = t_flat != -100
    num_valid = valid_mask.sum().clamp(min=1).float()

    xs = x_flat.chunk(chunks, dim=0)
    ts = t_flat.chunk(chunks, dim=0)
    ms = valid_mask.chunk(chunks, dim=0)

    total_ce = torch.zeros((), device=x.device, dtype=torch.float32)
    total_z = torch.zeros((), device=x.device, dtype=torch.float32)
    use_z = z_loss_weight > 0.0

    w_proj = w.to(p_dtype)
    dx_parts = []
    inv_n_scaled = grad_scale / num_valid

    for xc, tc, mc in zip(xs, ts, ms):
        logits = F.linear(xc, w_proj).float()
        lse = torch.logsumexp(logits, dim=-1)
        safe_tc = tc.clamp(min=0)
        tgt_logits = logits.gather(-1, safe_tc.unsqueeze(-1)).squeeze(-1)
        mcf = mc.float()
        total_ce = total_ce + ((lse - tgt_logits) * mcf).sum()
        if use_z:
            total_z = total_z + (lse.pow(2) * mcf).sum()

        probs = torch.exp(logits - lse.unsqueeze(-1))
        if use_z:
            dlogits = probs * (1.0 + 2.0 * z_loss_weight * lse).unsqueeze(-1)
        else:
            dlogits = probs
        one_hot_neg = -torch.ones((xc.size(0), 1), device=x.device, dtype=torch.float32)
        dlogits = dlogits.scatter_add(-1, safe_tc.unsqueeze(-1), one_hot_neg)
        scale = (mcf * inv_n_scaled).unsqueeze(-1)
        dlogits_proj = (dlogits * scale).to(p_dtype)
        dx_parts.append((dlogits_proj @ w_proj).to(x.dtype))
        w_grad.add_((dlogits_proj.T @ xc).to(w_grad.dtype))

    loss = total_ce / num_valid
    if use_z:
        loss = loss + z_loss_weight * (total_z / num_valid)
    dx = torch.cat(dx_parts, dim=0).view_as(x)
    return loss * grad_scale, dx


@torch.no_grad()
def chunked_grpo_loss_and_grads(
    x: torch.Tensor,
    w: torch.Tensor,
    w_grad: torch.Tensor,
    targets: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    adv: torch.Tensor,
    tok_weight: torch.Tensor,
    chunks: int,
    clip_eps: float = 0.2,
    clip_eps_high: float = 0.28,
    kl_beta: float = 0.06,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-recompute, single-pass chunked GRPO policy + Schulman k3 KL loss & exact analytical grads.

    Avoids saving [B*T, 262144] logits across chunks during Stage 4 GRPO RL on 16 GiB TPU chips.
    Returns (pg_loss, kl_loss, dX) while accumulating dW into w_grad.
    """
    p_dtype = _proj_dtype(x)
    x_flat = x.reshape(-1, x.size(-1)).to(p_dtype)
    t_flat = targets.reshape(-1).clamp(min=0)
    old_flat = old_lp.reshape(-1).float()
    ref_flat = ref_lp.reshape(-1).float()
    adv_flat = adv.expand_as(targets).reshape(-1).float()
    w_flat = tok_weight.reshape(-1).float()

    xs = x_flat.chunk(chunks, dim=0)
    ts = t_flat.chunk(chunks, dim=0)
    olds = old_flat.chunk(chunks, dim=0)
    refs = ref_flat.chunk(chunks, dim=0)
    advs = adv_flat.chunk(chunks, dim=0)
    ws = w_flat.chunk(chunks, dim=0)

    w_proj = w.to(p_dtype)
    total_pg = torch.zeros((), device=x.device, dtype=torch.float32)
    total_kl = torch.zeros((), device=x.device, dtype=torch.float32)
    dx_parts = []

    for xc, tc, old_c, ref_c, adv_c, wc in zip(xs, ts, olds, refs, advs, ws):
        logits = F.linear(xc, w_proj).float()
        lse = torch.logsumexp(logits, dim=-1)
        tgt_logits = logits.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
        new_lp_c = tgt_logits - lse

        # Clipped GRPO surrogate + exact derivative wrt new_lp_c
        lr_raw = new_lp_c - old_c
        lr_in = ((lr_raw > -10.0) & (lr_raw < 10.0)).float()
        ratio = torch.exp(lr_raw.clamp(-10.0, 10.0))
        surr1 = ratio * adv_c
        surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps_high) * adv_c
        pg_tok = -torch.minimum(surr1, surr2)
        # When surr1 <= surr2, unclipped branch is active: d(-surr1)/d(new_lp) = -surr1 * lr_in
        # When surr2 < surr1, ratio is strictly outside clip interval so derivative is 0
        dpg_dlp = torch.where(surr1 <= surr2, -surr1, torch.zeros_like(surr1)) * lr_in

        # Schulman k3 KL penalty + exact derivative wrt new_lp_c
        kl_raw = ref_c - new_lp_c
        kl_in = ((kl_raw > -3.0) & (kl_raw < 3.0)).float()
        kl_diff = kl_raw.clamp(-3.0, 3.0)
        exp_kl = torch.exp(kl_diff)
        kl_tok = exp_kl - kl_diff - 1.0
        dkl_dlp = (1.0 - exp_kl) * kl_in

        total_pg = total_pg + (pg_tok * wc).sum()
        total_kl = total_kl + (kl_tok * wc).sum()

        # Chain rule from new_lp = z_y - lse to logits z: dL/dz_j = g_lp * (1_{j=y} - p_j)
        g_lp = wc * (dpg_dlp + kl_beta * dkl_dlp)
        probs = torch.exp(logits - lse.unsqueeze(-1))
        dlogits = -g_lp.unsqueeze(-1) * probs
        dlogits = dlogits.scatter_add(-1, tc.unsqueeze(-1), g_lp.unsqueeze(-1))
        dlogits_proj = dlogits.to(p_dtype)
        dx_parts.append((dlogits_proj @ w_proj).to(x.dtype))
        w_grad.add_((dlogits_proj.T @ xc).to(w_grad.dtype))

    dx = torch.cat(dx_parts, dim=0).view_as(x)
    return total_pg, total_kl, dx


class MiniAgentGPT(nn.Module):
    """Exact Gemma 3 270M Causal LM architecture with strictly random weight initialization.

    - 18 layers, d_model=640, d_ff=2048 (GeGLU gelu_pytorch_tanh)
    - 4 Q heads / 1 KV head (MQA), head_dim=256, query_pre_attn_scalar=256
    - 5:1 local sliding_window=512 (RoPE base 10,000) / global full attention (RoPE base 1,000,000)
    - 4 Gemma3RMSNorms per layer + QK-Norm, sqrt(d_model) input embedding scaling, tied 262,144 vocab
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_scale = math.sqrt(float(cfg.d_model))
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Gemma3Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = Gemma3RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        cos_g, sin_g = precompute_rope(cfg.max_seq_len, cfg.head_dim, base=cfg.rope_base)
        cos_l, sin_l = precompute_rope(cfg.max_seq_len, cfg.head_dim, base=cfg.rope_local_base)
        self.register_buffer("cos_global", cos_g, persistent=False)
        self.register_buffer("sin_global", sin_g, persistent=False)
        self.register_buffer("cos_local", cos_l, persistent=False)
        self.register_buffer("sin_local", sin_l, persistent=False)
        if cfg.sliding_window > 0:
            self.register_buffer(
                "sliding_attn_mask",
                build_sliding_causal_mask(cfg.max_seq_len, cfg.sliding_window),
                persistent=False,
            )
        else:
            self.sliding_attn_mask = None

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=self.cfg.initializer_range)
        elif isinstance(module, Gemma3RMSNorm):
            nn.init.zeros_(module.weight)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.tok_emb.weight if self.lm_head is None else self.lm_head.weight

    def num_parameters(self, non_embedding: bool = False) -> int:
        total = sum(p.numel() for p in self.parameters())
        if non_embedding:
            total -= self.tok_emb.weight.numel()
        return total

    def forward_hidden(self, idx: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx) * self.embed_scale
        cos_g, sin_g = self.cos_global[:T], self.sin_global[:T]
        cos_l, sin_l = self.cos_local[:T], self.sin_local[:T]
        slide_mask = (
            self.sliding_attn_mask[:, :, :T, :T]
            if (attn_mask is None and self.sliding_attn_mask is not None and T > self.cfg.sliding_window)
            else attn_mask
        )

        ckpt_every = int(getattr(self.cfg, "grad_checkpoint_every", 0))
        use_ckpt = getattr(self.cfg, "grad_checkpoint", False) and self.training and ckpt_every > 0
        for i, blk in enumerate(self.blocks):
            cos, sin = (cos_l, sin_l) if blk.is_sliding else (cos_g, sin_g)
            lmask = slide_mask if blk.is_sliding else attn_mask
            if use_ckpt and (i % ckpt_every == 0):
                x = checkpoint(blk, x, cos, sin, lmask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, attn_mask=lmask)
        return self.norm(x)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.forward_hidden(idx, attn_mask=attn_mask)
        if targets is None:
            return F.linear(x, self.output_weight.to(x.dtype))

        p_dtype = _proj_dtype(x)
        x_flat = x.reshape(-1, x.size(-1)).to(p_dtype)
        t_flat = targets.reshape(-1)
        valid_mask = t_flat != -100
        num_valid = valid_mask.sum().clamp(min=1).float()

        chunks = max(1, self.cfg.ce_chunks)
        xs = x_flat.chunk(chunks, dim=0)
        ts = t_flat.chunk(chunks, dim=0)
        ms = valid_mask.chunk(chunks, dim=0)

        w_proj = self.output_weight.to(p_dtype)
        total_ce = torch.zeros((), device=x.device, dtype=torch.float32)
        total_z = torch.zeros((), device=x.device, dtype=torch.float32)
        use_z = self.cfg.z_loss_weight > 0.0

        for xc, tc, mc in zip(xs, ts, ms):
            logits = F.linear(xc, w_proj).float()
            safe_tc = tc.clamp(min=0)
            ce_vec = F.cross_entropy(logits, safe_tc, reduction="none")
            mcf = mc.float()
            total_ce = total_ce + (ce_vec * mcf).sum()
            if use_z:
                lse = torch.logsumexp(logits, dim=-1)
                total_z = total_z + (lse.pow(2) * mcf).sum()

        loss = total_ce / num_valid
        if use_z:
            loss = loss + self.cfg.z_loss_weight * (total_z / num_valid)
        return loss

    def compute_per_token_logprobs(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        chunks: int = 16,
    ) -> torch.Tensor:
        B, T = idx.shape
        x = self.forward_hidden(idx)
        p_dtype = _proj_dtype(x)
        x_flat = x.reshape(-1, x.size(-1)).to(p_dtype)
        t_flat = targets.reshape(-1).clamp(min=0)
        xs = x_flat.chunk(chunks, dim=0)
        ts = t_flat.chunk(chunks, dim=0)
        w_proj = self.output_weight.to(p_dtype)
        lp_parts = []
        for xc, tc in zip(xs, ts):
            logits = F.linear(xc, w_proj).float()
            lse = torch.logsumexp(logits, dim=-1)
            tgt_logits = logits.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
            lp_parts.append(tgt_logits - lse)
        return torch.cat(lp_parts, dim=0).view(B, T)

    def init_kv_cache(
        self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype = torch.bfloat16
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = (self.cfg.n_layers, batch_size, self.cfg.n_kv_heads, max_len, self.cfg.head_dim)
        return torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype)

    def forward_with_cache(
        self,
        idx: torch.Tensor,
        cache_pos: torch.Tensor,
        attn_mask: torch.Tensor,
        k_caches: torch.Tensor,
        v_caches: torch.Tensor,
        rope_pos: Optional[torch.Tensor] = None,
        sliding_attn_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.tok_emb(idx) * self.embed_scale
        rpos = cache_pos if rope_pos is None else rope_pos
        cos_g, sin_g = self.cos_global[rpos], self.sin_global[rpos]
        cos_l, sin_l = self.cos_local[rpos], self.sin_local[rpos]
        if cos_g.ndim == 3:
            cos_g = cos_g.unsqueeze(1)
            sin_g = sin_g.unsqueeze(1)
            cos_l = cos_l.unsqueeze(1)
            sin_l = sin_l.unsqueeze(1)
        sl_mask = attn_mask if sliding_attn_mask is None else sliding_attn_mask
        new_ks = []
        new_vs = []
        for i, blk in enumerate(self.blocks):
            cos, sin = (cos_l, sin_l) if blk.is_sliding else (cos_g, sin_g)
            lmask = sl_mask if blk.is_sliding else attn_mask
            x, nk, nv = blk.forward_decode(x, cos, sin, k_caches[i], v_caches[i], cache_pos, lmask)
            new_ks.append(nk)
            new_vs.append(nv)
        x = self.norm(x)
        # Only project the last token during KV-cache prefill/decode (huge HBM saving with 262k vocab!)
        p_dtype = _proj_dtype(x)
        logits = F.linear(x[:, -1:, :].to(p_dtype), self.output_weight.to(p_dtype))
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


Gemma3Model = MiniAgentGPT


def save_checkpoint(model: MiniAgentGPT, path: str, extra: Optional[dict] = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "config": model.cfg.to_dict(),
        "model": state,
        "extra": extra or {},
    }
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, device: torch.device, max_seq_len: Optional[int] = None) -> Tuple[MiniAgentGPT, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg_dict = payload["config"]
    if max_seq_len is not None:
        cfg_dict["max_seq_len"] = max_seq_len
    cfg = ModelConfig(**cfg_dict)
    model = MiniAgentGPT(cfg)
    model.load_state_dict(payload["model"], strict=True)
    model = model.to(device)
    return model, payload.get("extra", {})
