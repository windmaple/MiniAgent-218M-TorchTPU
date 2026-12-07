from dataclasses import dataclass, asdict
import json

@dataclass
class ModelConfig:
    vocab_size: int = 49152
    d_model: int = 1024
    n_layers: int = 28
    n_heads: int = 16
    n_kv_heads: int = 4
    d_ff: int = 2816
    max_seq_len: int = 3072
    rope_base: float = 100000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    ce_chunks: int = 8
    z_loss_weight: float = 1e-4
    grad_checkpoint: bool = True
    grad_checkpoint_every: int = 1

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

    def to_dict(self):
        return asdict(self)

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path) as f:
            return cls(**json.load(f))
