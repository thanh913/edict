"""
Attention layer with paged KV cache, using FlashInfer.

- Triton kernel stores projected K, V into the cache at slot_mapping positions.
- Prefill: FlashInfer BatchPrefillWithPagedKVCacheWrapper.
- Decode: FlashInfer BatchDecodeWithPagedKVCacheWrapper.

The inference actor calls plan() on the appropriate wrapper before the forward pass.
Each Attention layer just calls wrapper.run() with its Q and the shared KV cache.
"""

from dataclasses import dataclass

import torch
from torch import nn
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Step context: per-forward-pass metadata that attention layers need.
#
# Set by ModelRunner before each forward pass, read by every Attention layer.
# ---------------------------------------------------------------------------


@dataclass
class StepContext:
    # Maps each new token to a flat page index in the KV cache.
    # Used by the Triton store kernel to scatter K, V into cache.
    slot_mapping: torch.Tensor | None = None

    # FlashInfer wrappers -- plan() already called before set_context().
    # For mixed/extend batches: prefill_wrapper is set.
    # For pure decode (CUDA graph path): decode_wrapper is set.
    prefill_wrapper: object | None = None
    decode_wrapper: object | None = None

    # Indices of the last token in each sequence's extend (for compute_logits).
    # Set for extend path (variable Q lengths). None for pure decode (1 token per seq).
    last_token_indices: torch.Tensor | None = None


_CONTEXT = StepContext()


def get_context() -> StepContext:
    return _CONTEXT


def set_context(**kwargs) -> None:
    global _CONTEXT
    _CONTEXT = StepContext(**kwargs)


# ---------------------------------------------------------------------------
# Triton kernel: scatter K, V into paged cache
# ---------------------------------------------------------------------------


@triton.jit
def _store_kv_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    """One program per token. Copies that token's K and V into the cache slot."""
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1:
        return

    offsets = tl.arange(0, D)
    k = tl.load(key_ptr + idx * key_stride + offsets)
    v = tl.load(value_ptr + idx * value_stride + offsets)

    cache_offset = slot * D + offsets
    tl.store(k_cache_ptr + cache_offset, k)
    tl.store(v_cache_ptr + cache_offset, v)


def store_kv(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
):
    """Store projected keys and values into the paged KV cache.

    Args:
        key:          (num_tokens, num_kv_heads, head_dim)
        value:        (num_tokens, num_kv_heads, head_dim)
        k_cache:      (num_pages, num_kv_heads, head_dim) -- one layer, NHD layout
        v_cache:      same shape
        slot_mapping: (num_tokens,) -- maps each token to a flat page index
    """
    N, num_kv_heads, head_dim = key.shape
    D = num_kv_heads * head_dim

    _store_kv_kernel[(N,)](
        key, key.stride(0),
        value, value.stride(0),
        k_cache, v_cache,
        slot_mapping,
        D,
    )


# ---------------------------------------------------------------------------
# Attention module
# ---------------------------------------------------------------------------


class Attention(nn.Module):
    def __init__(self, num_heads: int, head_dim: int, scale: float, num_kv_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        # Per-layer KV cache views -- assigned by inference actor after KVCache allocation.
        self.k_cache: torch.Tensor = torch.tensor([])
        self.v_cache: torch.Tensor = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Args:
            q: (num_tokens, num_heads, head_dim)
            k: (num_tokens, num_kv_heads, head_dim)
            v: (num_tokens, num_kv_heads, head_dim)
        Returns:
            output: (num_tokens, num_heads, head_dim)
        """
        ctx = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache

        # Store new K, V into the paged cache.
        if k_cache.numel() and v_cache.numel():
            store_kv(k, v, k_cache, v_cache, ctx.slot_mapping)

        # FlashInfer expects (num_pages, page_size, kv_heads, head_dim) for NHD.
        # Our cache is (num_pages, kv_heads, head_dim) with page_size=1, so unsqueeze.
        paged_kv = (k_cache.unsqueeze(1), v_cache.unsqueeze(1))

        # FlashInfer: wrapper.run() -- plan() was already called by model runner.
        if ctx.prefill_wrapper is not None:
            o = ctx.prefill_wrapper.run(q=q, paged_kv_cache=paged_kv)
        else:
            o = ctx.decode_wrapper.run(q=q, paged_kv_cache=paged_kv)

        return o
