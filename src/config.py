from dataclasses import dataclass, asdict
import json


@dataclass
class ModelConfig:
    """Exact Gemma 3 270M architecture configuration (randomly initialized, zero pretrained weights)."""
    arch: str = "gemma3_270m"
    vocab_size: int = 262144
    d_model: int = 640
    n_layers: int = 18
    n_heads: int = 4
    n_kv_heads: int = 1
    head_dim: int = 256
    d_ff: int = 2048
    max_seq_len: int = 2048
    query_pre_attn_scalar: float = 256.0
    sliding_window: int = 512
    sliding_window_pattern: int = 6  # 5 sliding_attention + 1 full_attention (layers 5, 11, 17)
    rope_local_base: float = 10000.0
    rope_base: float = 1000000.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    tie_embeddings: bool = True
    ce_chunks: int = 16
    z_loss_weight: float = 1e-4
    grad_checkpoint: bool = True
    grad_checkpoint_every: int = 0

    def is_sliding_layer(self, layer_idx: int) -> bool:
        return self.sliding_window > 0 and ((layer_idx + 1) % self.sliding_window_pattern != 0)

    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            return cls(**json.load(f))
