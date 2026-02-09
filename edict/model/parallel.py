"""Tensor-parallel layer implementations.

Each layer attaches a `weight_loader` to its parameters that handles TP
sharding at load time. When torch.distributed is not initialized (single-GPU),
everything falls back to plain behavior — no regression.

These are "commodity" TP layers (same pattern in nano-vllm, mini-sglang, vLLM).
The real Monarch differentiation is in the actor mesh orchestration (chunk 2).
"""

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from edict.model.attention import get_context


# ---------------------------------------------------------------------------
# TP helpers
# ---------------------------------------------------------------------------


def get_tp_rank() -> int:
    return dist.get_rank() if dist.is_initialized() else 0


def get_tp_size() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


# ---------------------------------------------------------------------------
# Column-parallel linear (output dim sharded, no communication in forward)
# ---------------------------------------------------------------------------


class ColumnParallelLinear(nn.Module):
    def __init__(self, input_size: int, output_size: int, bias: bool = True):
        super().__init__()
        tp_size = get_tp_size()
        self.input_size = input_size
        self.output_size = output_size
        self.output_size_per_rank = output_size // tp_size

        self.weight = nn.Parameter(torch.empty(self.output_size_per_rank, input_size))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.output_size_per_rank))
        else:
            self.register_parameter("bias", None)

        self.weight.weight_loader = self._weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self._weight_loader

    def _weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        tp_rank = get_tp_rank()
        shard_size = param.shape[0]
        param.data.copy_(loaded_weight.narrow(0, tp_rank * shard_size, shard_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


# ---------------------------------------------------------------------------
# Row-parallel linear (input dim sharded, all_reduce in forward)
# ---------------------------------------------------------------------------


class RowParallelLinear(nn.Module):
    def __init__(self, input_size: int, output_size: int, bias: bool = True):
        super().__init__()
        tp_size = get_tp_size()
        self.input_size = input_size
        self.output_size = output_size
        self.input_size_per_rank = input_size // tp_size
        self.tp_size = tp_size

        self.weight = nn.Parameter(torch.empty(output_size, self.input_size_per_rank))
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
        else:
            self.register_parameter("bias", None)

        self.weight.weight_loader = self._weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self._bias_loader

    def _weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        tp_rank = get_tp_rank()
        shard_size = param.shape[1]
        param.data.copy_(loaded_weight.narrow(1, tp_rank * shard_size, shard_size))

    def _bias_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # Bias is NOT sharded for row-parallel (full output_size, added after all_reduce).
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight)
        if self.tp_size > 1:
            dist.all_reduce(out)
        if self.bias is not None:
            out = out + self.bias
        return out


# ---------------------------------------------------------------------------
# QKV-parallel linear (fused Q/K/V with per-head sharding)
# ---------------------------------------------------------------------------


class QKVParallelLinear(ColumnParallelLinear):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        bias: bool = True,
    ):
        tp_size = get_tp_size()
        self.num_heads_per_rank = num_heads // tp_size
        self.num_kv_heads_per_rank = num_kv_heads // tp_size
        self.head_dim = head_dim
        self.q_size = self.num_heads_per_rank * head_dim
        self.kv_size = self.num_kv_heads_per_rank * head_dim

        # Total output across all heads (before TP sharding).
        total_output = (num_heads + 2 * num_kv_heads) * head_dim
        super().__init__(hidden_size, total_output, bias)

        # Override weight_loader from ColumnParallelLinear — QKV needs shard_id.
        self.weight.weight_loader = self._qkv_weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self._qkv_weight_loader

    def _qkv_weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: str,
    ):
        tp_rank = get_tp_rank()
        tp_size = get_tp_size()

        # Per-rank shard of this Q/K/V component.
        shard_size = loaded_weight.shape[0] // tp_size
        shard = loaded_weight.narrow(0, tp_rank * shard_size, shard_size)

        # Place into correct offset within fused [Q|K|V] parameter.
        offsets = {"q": 0, "k": self.q_size, "v": self.q_size + self.kv_size}
        param.data.narrow(0, offsets[shard_id], shard_size).copy_(shard)


# ---------------------------------------------------------------------------
# Merged column-parallel linear (fused gate+up with independent sharding)
# ---------------------------------------------------------------------------


class MergedColumnParallelLinear(ColumnParallelLinear):
    def __init__(self, input_size: int, output_sizes: list[int], bias: bool = True):
        self.output_sizes = output_sizes
        tp_size = get_tp_size()
        self.shard_sizes = [s // tp_size for s in output_sizes]

        total_output = sum(output_sizes)
        super().__init__(input_size, total_output, bias)

        self.weight.weight_loader = self._merged_weight_loader
        if self.bias is not None:
            self.bias.weight_loader = self._merged_weight_loader

    def _merged_weight_loader(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: int,
    ):
        tp_rank = get_tp_rank()
        tp_size = get_tp_size()

        shard_size = loaded_weight.shape[0] // tp_size
        shard = loaded_weight.narrow(0, tp_rank * shard_size, shard_size)

        offset = sum(self.shard_sizes[:shard_id])
        param.data.narrow(0, offset, self.shard_sizes[shard_id]).copy_(shard)


# ---------------------------------------------------------------------------
# Vocab-parallel embedding (vocabulary sharded across ranks)
# ---------------------------------------------------------------------------


class VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        tp_size = get_tp_size()
        tp_rank = get_tp_rank()
        self.vocab_size = vocab_size
        self.tp_size = tp_size
        self.shard_size = vocab_size // tp_size
        self.vocab_start = tp_rank * self.shard_size
        self.vocab_end = self.vocab_start + self.shard_size

        self.weight = nn.Parameter(torch.empty(self.shard_size, embedding_dim))
        self.weight.weight_loader = self._weight_loader

    def _weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight[self.vocab_start : self.vocab_end])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = (input_ids - self.vocab_start).clamp(0, self.shard_size - 1)
        output = F.embedding(local_ids, self.weight)
        output = output * mask.unsqueeze(-1)
        if self.tp_size > 1:
            dist.all_reduce(output)
        return output


# ---------------------------------------------------------------------------
# Parallel LM head (sharded vocab, all_gather for full logits)
# ---------------------------------------------------------------------------


class ParallelLMHead(VocabParallelEmbedding):
    """Sharded lm_head that all_gathers so every rank sees full-vocab logits.

    Using all_gather (not gather-to-rank-0) so sampling logic stays uniform
    across ranks — important for Monarch ActorMesh where all ranks run identical code.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        if ctx.last_token_indices is not None:
            hidden_states = hidden_states[ctx.last_token_indices]

        logits = F.linear(hidden_states, self.weight)  # (batch, shard_size)

        if self.tp_size > 1:
            gathered = [torch.empty_like(logits) for _ in range(self.tp_size)]
            dist.all_gather(gathered, logits)
            logits = torch.cat(gathered, dim=-1)

        return logits
