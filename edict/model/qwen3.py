"""
Qwen3 model with paged KV cache and tensor-parallel support.

TP-aware layers from parallel.py handle weight sharding and communication.
When torch.distributed is not initialized, everything falls back to single-GPU.
"""

import os
from glob import glob

import torch
from torch import nn
from safetensors import safe_open
from transformers import AutoConfig

from edict.model.attention import Attention
from edict.model.layers import RMSNorm, SiluAndMul, Sampler, RotaryEmbedding
from edict.model.parallel import (
    get_tp_size,
    QKVParallelLinear,
    RowParallelLinear,
    MergedColumnParallelLinear,
    VocabParallelEmbedding,
    ParallelLMHead,
)


# ---------------------------------------------------------------------------
# Weight loading (HuggingFace safetensors → edict model)
# ---------------------------------------------------------------------------


def _default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def load_weights(model: nn.Module, model_path: str):
    packed = getattr(model, "packed_modules_mapping", {})

    for file in sorted(glob(os.path.join(model_path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for name in f.keys():
                weight = f.get_tensor(name)
                # HF models use "model." prefix for transformer layers;
                # our flat Qwen3ForCausalLM does not.
                param_name = name.removeprefix("model.")

                # Check if this weight maps to a packed (fused) parameter.
                for orig_key, (fused_key, shard_id) in packed.items():
                    if orig_key in param_name:
                        fused_name = param_name.replace(orig_key, fused_key)
                        param = model.get_parameter(fused_name)
                        param.weight_loader(param, weight, shard_id)
                        break
                else:
                    param = model.get_parameter(param_name)
                    loader = getattr(param, "weight_loader", _default_weight_loader)
                    loader(param, weight)


# ---------------------------------------------------------------------------
# Qwen3 Attention block
# ---------------------------------------------------------------------------


class Qwen3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position: int,
        rms_norm_eps: float,
        rope_theta: float,
        qkv_bias: bool,
    ):
        super().__init__()
        tp_size = get_tp_size()
        # Per-rank head counts (num_heads/num_kv_heads args are TOTAL from config).
        self.num_heads = num_heads // tp_size
        self.num_kv_heads = num_kv_heads // tp_size
        self.head_dim = head_dim
        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim

        self.qkv_proj = QKVParallelLinear(
            hidden_size, num_heads, num_kv_heads, head_dim, bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(num_heads * head_dim, hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(head_dim, max_position, base=rope_theta)
        self.attn = Attention(self.num_heads, head_dim, head_dim ** -0.5, self.num_kv_heads)

        if not qkv_bias:
            self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.qkv_bias = qkv_bias

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        return self.o_proj(o.reshape(-1, self.num_heads * self.head_dim))


# ---------------------------------------------------------------------------
# Qwen3 MLP
# ---------------------------------------------------------------------------


class Qwen3MLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size, [intermediate_size, intermediate_size], bias=False,
        )
        self.down_proj = RowParallelLinear(intermediate_size, hidden_size, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_up_proj(x)))


# ---------------------------------------------------------------------------
# Qwen3 Decoder Layer
# ---------------------------------------------------------------------------


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=getattr(config, "rope_theta", 1000000),
            qkv_bias=getattr(config, "attention_bias", True),
        )
        self.mlp = Qwen3MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


# ---------------------------------------------------------------------------
# Qwen3 Full Model
# ---------------------------------------------------------------------------


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)

        self.sampler = Sampler()

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Last-token extraction + all_gather handled inside ParallelLMHead.
        return self.lm_head(hidden_states)

    @classmethod
    def from_pretrained(cls, model_path: str, dtype: torch.dtype = torch.float16) -> "Qwen3ForCausalLM":
        config = AutoConfig.from_pretrained(model_path)
        with torch.device("cuda"):
            model = cls(config).to(dtype)
        # Resolve HF model ID to local snapshot directory.
        if not os.path.isdir(model_path):
            from huggingface_hub import snapshot_download
            model_path = snapshot_download(model_path)
        load_weights(model, model_path)
        model.eval()
        return model
