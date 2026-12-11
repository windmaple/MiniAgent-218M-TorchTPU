import math
import os
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(orig_dtype)


def precompute_rope(max_seq_len: int, head_dim: int, base: float = 100000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)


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


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = cfg.n_heads // cfg.n_kv_heads

        self.norm1 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

        self.norm2 = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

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
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        k, v = self._expand_kv(k, v)

        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(y)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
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
        B, T, C = x.shape
        h = self.norm1(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k_new = self.k_norm(self.k_proj(h).view(B, T, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v_new = self.v_proj(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k_new = apply_rope(k_new, cos, sin)

        idx = cache_pos.view(1, 1, T, 1).expand(B, self.n_kv_heads, T, self.head_dim)
        k_cache = k_cache.scatter(2, idx, k_new.to(k_cache.dtype))
        v_cache = v_cache.scatter(2, idx, v_new.to(v_cache.dtype))

        k_full, v_full = self._expand_kv(k_cache, v_cache)
        y = F.scaled_dot_product_attention(q, k_full, v_full, attn_mask=attn_mask.to(q.dtype), is_causal=False)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.o_proj(y)
        h2 = self.norm2(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, k_cache, v_cache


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

    Meant to be wrapped in torch.compile(backend="tpu", dynamic=False) separately from
    model.forward_hidden() so XLA never retains more than one chunk of [N_chunk, V] float32 logits
    in HBM while accumulating dW directly into w_grad and returning (scaled_loss, dX).
    """
    x_flat = x.reshape(-1, x.size(-1))
    t_flat = targets.reshape(-1)
    valid_mask = t_flat != -100
    num_valid = valid_mask.sum().clamp(min=1).float()

    xs = x_flat.chunk(chunks, dim=0)
    ts = t_flat.chunk(chunks, dim=0)
    ms = valid_mask.chunk(chunks, dim=0)

    total_ce = torch.zeros((), device=x.device, dtype=torch.float32)
    total_z = torch.zeros((), device=x.device, dtype=torch.float32)
    use_z = z_loss_weight > 0.0

    w_proj = w.to(x_flat.dtype)
    dw = torch.zeros(w.shape, device=w.device, dtype=torch.float32)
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
        dlogits_proj = (dlogits * scale).to(x_flat.dtype)
        dx_parts.append(dlogits_proj @ w_proj)
        dw = dw + (dlogits_proj.T @ xc).float()

    w_grad.add_(dw.to(w_grad.dtype))
    loss = total_ce / num_valid
    if use_z:
        loss = loss + z_loss_weight * (total_z / num_valid)
    dx = torch.cat(dx_parts, dim=0).view_as(x)
    return loss * grad_scale, dx


class MiniAgentGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        cos, sin = precompute_rope(cfg.max_seq_len, cfg.head_dim, base=cfg.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.apply(self._init_weights)
        resid_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.down_proj.weight, mean=0.0, std=resid_std)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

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
        x = self.tok_emb(idx)
        cos = self.cos[:T]
        sin = self.sin[:T]
        ckpt_every = int(getattr(self.cfg, "grad_checkpoint_every", 1))
        use_ckpt = getattr(self.cfg, "grad_checkpoint", False) and self.training and ckpt_every > 0
        for i, blk in enumerate(self.blocks):
            if use_ckpt and (i % ckpt_every == 0):
                x = checkpoint(blk, x, cos, sin, attn_mask, use_reentrant=False)
            else:
                x = blk(x, cos, sin, attn_mask=attn_mask)
        return self.norm(x)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.forward_hidden(idx, attn_mask=attn_mask)
        if targets is None:
            return F.linear(x, self.output_weight)

        x_flat = x.reshape(-1, x.size(-1))
        t_flat = targets.reshape(-1)
        valid_mask = t_flat != -100
        num_valid = valid_mask.sum().clamp(min=1).float()
        chunks = max(1, self.cfg.ce_chunks)
        xs = x_flat.chunk(chunks, dim=0)
        ts = t_flat.chunk(chunks, dim=0)
        ms = valid_mask.chunk(chunks, dim=0)

        w_proj = self.output_weight.to(x_flat.dtype)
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
        chunks: int = 8,
    ) -> torch.Tensor:
        B, T = idx.shape
        x = self.forward_hidden(idx)
        x_flat = x.reshape(-1, x.size(-1))
        t_flat = targets.reshape(-1).clamp(min=0)
        xs = x_flat.chunk(chunks, dim=0)
        ts = t_flat.chunk(chunks, dim=0)
        w = self.output_weight
        lp_parts = []
        for xc, tc in zip(xs, ts):
            logits = F.linear(xc, w).float()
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
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.tok_emb(idx)
        rpos = cache_pos if rope_pos is None else rope_pos
        cos = self.cos[rpos]
        sin = self.sin[rpos]
        if cos.ndim == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        new_ks = []
        new_vs = []
        for i, blk in enumerate(self.blocks):
            x, nk, nv = blk.forward_decode(x, cos, sin, k_caches[i], v_caches[i], cache_pos, attn_mask)
            new_ks.append(nk)
            new_vs.append(nv)
        x = self.norm(x)
        # Only project the last token during KV-cache prefill/decode (saves >5 GiB HBM at B=32, P=1664!)
        logits = F.linear(x[:, -1:, :], self.output_weight)
        return logits, torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0)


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
