from typing import List, Optional, Tuple
import torch
import torch.nn.functional as F

from model import MiniAgentGPT


def _sample_from_logits(logits: torch.Tensor, temp: torch.Tensor, top_p: float, top_k: int = 64) -> torch.Tensor:
    # Fast XLA-native top-k + top-p + Gumbel-max sampling (avoids full-vocab sort & multinomial!)
    scaled = logits.float() / temp
    top_vals, top_idx = torch.topk(scaled, k=top_k, dim=-1, largest=True, sorted=True)
    if 0.0 < top_p < 1.0:
        probs = F.softmax(top_vals, dim=-1)
        cumprobs = torch.cumsum(probs, dim=-1)
        mask = (cumprobs - probs) > top_p
        top_vals = top_vals.masked_fill(mask, -1e9)
    u = torch.rand_like(top_vals).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    sampled_k = (top_vals + gumbel).argmax(dim=-1, keepdim=True)
    return top_idx.gather(-1, sampled_k).squeeze(-1)


class _CompiledBucket:
    """Static-shape TPU-compiled prefill + decode bucket with on-TPU prefill mask construction (zero 415MB CPU transfer!)."""

    def __init__(self, model: MiniAgentGPT, device: torch.device, batch_size: int, prefill_len: int, max_len: int):
        self.model = model
        self.device = device
        self.B = batch_size
        self.P = prefill_len
        self.L = max_len
        B, P, L = self.B, self.P, self.L

        # Constant [1, P, P] lower-triangular mask + diagonal kept resident on TPU (~2.5 MB once!)
        tril_p = torch.tril(torch.ones((P, P), dtype=torch.bool, device=device))
        eye_p = torch.eye(P, dtype=torch.bool, device=device)
        cache_pos_pre = torch.arange(P, device=device, dtype=torch.long)
        self._cache_pos_pre = cache_pos_pre

        def _prefill_step(idx, rope_pos, valid_keys, k_c, v_c):
            # Build [B, 1, P, L] causal mask directly on TPU HBM from [B, L] bool valid_keys (180 KB)!
            vk_p = valid_keys[:, :P].unsqueeze(1)  # [B, 1, P]
            q_mask = (tril_p.unsqueeze(0) & vk_p) | eye_p.unsqueeze(0)  # [B, P, P]
            pre_mask_p = torch.where(q_mask, 0.0, -1e9).to(torch.bfloat16)
            tail_mask = torch.full((B, P, L - P), -1e9, dtype=torch.bfloat16, device=idx.device)
            full_mask = torch.cat([pre_mask_p, tail_mask], dim=-1).unsqueeze(1)  # [B, 1, P, L]
            return model.forward_with_cache(idx, cache_pos_pre, full_mask, k_c, v_c, rope_pos=rope_pos)

        def _decode_greedy(tok_in, cpos, rpos, valid_keys, k_c, v_c):
            cpos_n = cpos + 1
            rpos_n = (rpos + 1).clamp(max=L - 1)
            vk_n = valid_keys.scatter(1, cpos_n.view(1, 1).expand(B, 1), torch.ones((B, 1), device=valid_keys.device, dtype=torch.bool))
            dec_mask = torch.where(vk_n, 0.0, -1e9).to(torch.bfloat16).view(B, 1, 1, L)
            logits, k_c, v_c = model.forward_with_cache(tok_in.view(B, 1), cpos_n, dec_mask, k_c, v_c, rope_pos=rpos_n)
            next_tok = logits[:, 0, :].argmax(dim=-1)
            return next_tok, cpos_n, rpos_n, vk_n, k_c, v_c

        def _decode_sample(tok_in, cpos, rpos, valid_keys, k_c, v_c, temp_t):
            cpos_n = cpos + 1
            rpos_n = (rpos + 1).clamp(max=L - 1)
            vk_n = valid_keys.scatter(1, cpos_n.view(1, 1).expand(B, 1), torch.ones((B, 1), device=valid_keys.device, dtype=torch.bool))
            dec_mask = torch.where(vk_n, 0.0, -1e9).to(torch.bfloat16).view(B, 1, 1, L)
            logits, k_c, v_c = model.forward_with_cache(tok_in.view(B, 1), cpos_n, dec_mask, k_c, v_c, rope_pos=rpos_n)
            next_tok = _sample_from_logits(logits[:, 0, :], temp_t, top_p=0.95)
            return next_tok, cpos_n, rpos_n, vk_n, k_c, v_c

        self._compiled_prefill = torch.compile(_prefill_step, backend="tpu", dynamic=False)
        self._compiled_decode_greedy = torch.compile(_decode_greedy, backend="tpu", dynamic=False)
        self._compiled_decode_sample = torch.compile(_decode_sample, backend="tpu", dynamic=False)


class BatchedTPUGenerator:
    """Dual-bucket static-shape left-padded KV-cache generator (on-TPU mask + fast small-batch bucket for multi-turn tails!)."""

    def __init__(
        self,
        model: MiniAgentGPT,
        device: torch.device,
        batch_size: int = 128,
        prefill_len: int = 1152,
        max_new_tokens: int = 256,
        eos_ids: Tuple[int, ...] = (0, 2),
        small_batch_size: Optional[int] = 32,
    ):
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.prefill_len = prefill_len
        self.max_new_tokens = max_new_tokens
        self.max_len = prefill_len + max_new_tokens
        assert self.max_len <= model.cfg.max_seq_len, (
            f"max_len={self.max_len} exceeds model.cfg.max_seq_len={model.cfg.max_seq_len}"
        )
        self.eos_ids = set(eos_ids)
        self._temp_t = torch.tensor(0.85, device=device, dtype=torch.float32)

        self._main_bucket = _CompiledBucket(model, device, batch_size, prefill_len, self.max_len)
        self._small_bucket = (
            _CompiledBucket(model, device, small_batch_size, prefill_len, self.max_len)
            if (small_batch_size is not None and 0 < small_batch_size < batch_size)
            else None
        )

    @torch.no_grad()
    def _run_bucket(
        self,
        bucket: _CompiledBucket,
        prompt_token_lists: List[List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> List[List[int]]:
        self.model.eval()
        n_real = len(prompt_token_lists)
        B, P, L = bucket.B, bucket.P, bucket.L
        assert 1 <= n_real <= B
        gen_steps = min(max_new_tokens or self.max_new_tokens, self.max_new_tokens)

        trimmed = [p[-P:] if len(p) > P else p for p in prompt_token_lists]
        while len(trimmed) < B:
            trimmed.append([0])

        prompt_buf = torch.zeros((B, P), dtype=torch.long)
        rope_prefill = torch.zeros((B, P), dtype=torch.long)
        valid_keys = torch.zeros((B, L), dtype=torch.bool)
        lens = torch.zeros(B, dtype=torch.long)

        for b, p_ids in enumerate(trimmed):
            pl = max(1, len(p_ids))
            pad = P - pl
            lens[b] = pl
            prompt_buf[b, pad:P] = torch.tensor(p_ids, dtype=torch.long)
            rope_prefill[b, pad:P] = torch.arange(pl, dtype=torch.long)
            valid_keys[b, pad:P] = True

        # Transfer only tiny tensors (~1.2 MB total vs 415 MB previously!)
        prompt_buf = prompt_buf.to(self.device)
        rope_prefill = rope_prefill.to(self.device)
        valid_keys = valid_keys.to(self.device)
        lens = lens.to(self.device)

        k_c, v_c = self.model.init_kv_cache(B, L, self.device, dtype=torch.bfloat16)

        with torch.amp.autocast("tpu", dtype=torch.bfloat16):
            logits, k_c, v_c = bucket._compiled_prefill(
                prompt_buf, rope_prefill, valid_keys, k_c, v_c
            )

        if temperature <= 0.0:
            next_tok = logits[:, -1, :].argmax(dim=-1)
        else:
            self._temp_t.fill_(float(temperature))
            next_tok = _sample_from_logits(logits[:, -1, :], self._temp_t, top_p=top_p)

        generated = [[] for _ in range(n_real)]
        finished = [False] * n_real
        toks_cpu = next_tok[:n_real].cpu().tolist()
        for i, tid in enumerate(toks_cpu):
            generated[i].append(tid)
            if tid in self.eos_ids:
                finished[i] = True

        cpos = torch.tensor([P - 1], device=self.device, dtype=torch.long)
        rpos = (lens - 1).view(B, 1).clone()

        step_tok_buf = []
        for step in range(1, gen_steps):
            if all(finished):
                break
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                if temperature <= 0.0:
                    next_tok, cpos, rpos, valid_keys, k_c, v_c = bucket._compiled_decode_greedy(
                        next_tok, cpos, rpos, valid_keys, k_c, v_c
                    )
                else:
                    next_tok, cpos, rpos, valid_keys, k_c, v_c = bucket._compiled_decode_sample(
                        next_tok, cpos, rpos, valid_keys, k_c, v_c, self._temp_t
                    )
            step_tok_buf.append(next_tok[:n_real])
            if len(step_tok_buf) == 8 or step == gen_steps - 1:
                block = torch.stack(step_tok_buf, dim=1).cpu().tolist()
                step_tok_buf.clear()
                for i, seq_k in enumerate(block):
                    if finished[i]:
                        continue
                    for tid in seq_k:
                        generated[i].append(tid)
                        if tid in self.eos_ids:
                            finished[i] = True
                            break

        return generated

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_token_lists: List[List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> List[List[int]]:
        if self._small_bucket is not None and len(prompt_token_lists) <= self._small_bucket.B:
            return self._run_bucket(self._small_bucket, prompt_token_lists, max_new_tokens, temperature, top_p)
        return self._run_bucket(self._main_bucket, prompt_token_lists, max_new_tokens, temperature, top_p)

    def generate_many(
        self,
        prompt_token_lists: List[List[int]],
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> List[List[int]]:
        results = []
        n = len(prompt_token_lists)
        i = 0
        while i < n:
            rem = n - i
            if self._small_bucket is not None and rem <= self._small_bucket.B:
                chunk = prompt_token_lists[i : i + rem]
                results.extend(
                    self._run_bucket(self._small_bucket, chunk, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
                )
                i += rem
            else:
                chunk = prompt_token_lists[i : i + self.batch_size]
                results.extend(
                    self._run_bucket(self._main_bucket, chunk, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
                )
                i += len(chunk)
        return results
