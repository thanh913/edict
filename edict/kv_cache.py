"""
KV cache: physical GPU memory + block-level allocation with hash-based prefix dedup.

Two classes:
  - KVCache: owns the GPU tensor, knows the shape.
  - BlockManager: allocates/frees blocks, tracks prefix sharing via content hashing.

The GPU tensor is laid out so that each layer's cache can be viewed as
(num_pages, num_kv_heads, head_dim) with page_size=1, which is what
FlashInfer expects.  Internally we allocate in blocks of BLOCK_SIZE tokens
for efficient management; the block_table maps logical blocks to physical
blocks, and each block covers BLOCK_SIZE contiguous page slots.
"""

from collections import deque

import numpy as np
import torch
import xxhash

from edict.config import BLOCK_SIZE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_page_indices(block_table: list[int], seqlen: int) -> list[int]:
    """Convert block_table + seqlen to flat page indices for FlashInfer (page_size=1)."""
    pos = np.arange(seqlen, dtype=np.int32)
    bt = np.array(block_table, dtype=np.int32)
    return (bt[pos // BLOCK_SIZE] * BLOCK_SIZE + pos % BLOCK_SIZE).tolist()


def build_page_indices_batch(
    block_tables: list[list[int]],
    seqlens: list[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build page indices for a batch of sequences, vectorized.

    Returns (page_indices, kv_indptr) as int32 CPU tensors.
    page_indices is the flat concatenation of per-sequence page indices.
    kv_indptr[i] is the start offset of sequence i in page_indices.
    """
    bs = len(block_tables)
    seqlens_np = np.array(seqlens, dtype=np.int32)
    max_seqlen = int(seqlens_np.max())
    max_blocks = max(len(bt) for bt in block_tables)

    # Pad block tables into a 2D numpy array.
    bt = np.zeros((bs, max_blocks), dtype=np.int32)
    for i, table in enumerate(block_tables):
        bt[i, : len(table)] = table

    # Vectorized: page_index[seq, pos] = bt[seq, pos // BS] * BS + pos % BS
    positions = np.arange(max_seqlen, dtype=np.int32)
    page_indices_2d = bt[:, positions // BLOCK_SIZE] * BLOCK_SIZE + positions % BLOCK_SIZE

    # Mask out padding (positions >= seqlen).
    mask = positions[np.newaxis, :] < seqlens_np[:, np.newaxis]
    page_indices = torch.from_numpy(page_indices_2d[mask].copy())

    # Build indptr via cumulative sum of seqlens.
    indptr = np.zeros(bs + 1, dtype=np.int32)
    np.cumsum(seqlens_np, out=indptr[1:])
    kv_indptr = torch.from_numpy(indptr.copy())

    return page_indices, kv_indptr


# ---------------------------------------------------------------------------
# KVCache -- the GPU tensor
# ---------------------------------------------------------------------------


class KVCache:
    """Pre-allocated KV cache tensor on GPU.

    Stored as: (2, num_layers, num_pages, num_kv_heads, head_dim)
    where num_pages = num_blocks * BLOCK_SIZE and K=0, V=1.

    FlashInfer sees each layer as (num_pages, num_kv_heads, head_dim) -- NHD layout.
    The BlockManager allocates at block granularity (BLOCK_SIZE pages per block).
    """

    def __init__(
        self,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        gpu_memory_utilization: float = 0.9,
    ):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = BLOCK_SIZE

        # Figure out how many blocks fit in available VRAM.
        free, total = torch.cuda.mem_get_info()
        used = total - free
        stats = torch.cuda.memory_stats()
        peak = stats.get("allocated_bytes.all.peak", 0)
        current = stats.get("allocated_bytes.all.current", 0)

        bytes_per_page = 2 * num_layers * num_kv_heads * head_dim * dtype.itemsize
        bytes_per_block = bytes_per_page * BLOCK_SIZE
        budget = int(total * gpu_memory_utilization) - used - peak + current
        self.num_blocks = budget // bytes_per_block
        assert self.num_blocks > 0, (
            f"Not enough GPU memory for KV cache "
            f"(budget={budget / 1e9:.2f} GB, per_block={bytes_per_block} B)"
        )
        self.num_pages = self.num_blocks * BLOCK_SIZE

        self.tensor = torch.empty(
            2,
            num_layers,
            self.num_pages,
            num_kv_heads,
            head_dim,
            dtype=dtype,
            device="cuda",
        )

    @property
    def k(self) -> torch.Tensor:
        """(num_layers, num_pages, num_kv_heads, head_dim)"""
        return self.tensor[0]

    @property
    def v(self) -> torch.Tensor:
        return self.tensor[1]

    def k_layer(self, layer_id: int) -> torch.Tensor:
        """(num_pages, num_kv_heads, head_dim) -- NHD layout for FlashInfer."""
        return self.tensor[0, layer_id]

    def v_layer(self, layer_id: int) -> torch.Tensor:
        return self.tensor[1, layer_id]


# ---------------------------------------------------------------------------
# Block -- metadata for a single physical block
# ---------------------------------------------------------------------------


class Block:
    __slots__ = ("block_id", "ref_count", "hash", "token_ids")

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash: int = -1
        self.token_ids: list[int] = []

    def update(self, h: int, token_ids: list[int]):
        self.hash = h
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


# ---------------------------------------------------------------------------
# BlockManager -- allocation, dedup, free-list
# ---------------------------------------------------------------------------


class BlockManager:
    """Manages mapping from logical sequence blocks to physical KV cache blocks.

    Supports hash-based prefix deduplication: if two sequences share an
    identical prefix (at block granularity), they share physical blocks.

    Each block covers BLOCK_SIZE contiguous page slots in the KV cache.
    The slot index for token position p within block b is:
        slot = block_table[b] * BLOCK_SIZE + (p % BLOCK_SIZE)
    """

    def __init__(self, num_blocks: int):
        self.block_size = BLOCK_SIZE
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = {}
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        self.used_block_ids: set[int] = set()

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    # -- hashing --

    @staticmethod
    def _hash(token_ids: list[int], prefix: int = -1) -> int:
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # -- low-level block ops --

    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        assert block.ref_count == 0
        block.reset()
        self.free_block_ids.remove(block_id)
        self.used_block_ids.add(block_id)
        return block

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    # -- sequence-level ops --

    def can_allocate(self, seq) -> bool:
        return self.num_free_blocks >= seq.num_blocks

    def can_allocate_extend(self, seq, chunk_end_pos: int) -> bool:
        """Can we allocate blocks up to chunk_end_pos for this sequence?"""
        needed_blocks = (chunk_end_pos + self.block_size - 1) // self.block_size
        new_blocks = needed_blocks - len(seq.block_table)
        return self.num_free_blocks >= new_blocks

    def allocate_for_extend(self, seq, chunk_end_pos: int):
        """Allocate blocks for a sequence up to chunk_end_pos.

        First call (empty block_table): does prefix dedup.
        Subsequent calls: allocates fresh blocks to extend.
        """
        needed_blocks = (chunk_end_pos + self.block_size - 1) // self.block_size

        if not seq.block_table:
            # First allocation: do prefix dedup.
            self._allocate_with_dedup(seq, needed_blocks)
        else:
            # Extend: allocate fresh blocks for the new chunk.
            new_blocks = needed_blocks - len(seq.block_table)
            for _ in range(new_blocks):
                block_id = self.free_block_ids[0]
                self._allocate_block(block_id)
                seq.block_table.append(block_id)

    def allocate(self, seq):
        """Allocate all blocks for a sequence (non-chunked path)."""
        assert not seq.block_table
        self._allocate_with_dedup(seq, seq.num_blocks)

    def _allocate_with_dedup(self, seq, num_blocks: int):
        """Allocate num_blocks for seq with prefix dedup."""
        h = -1
        cache_miss = False

        for i in range(num_blocks):
            token_ids = seq.block(i)

            # Only hash full blocks (partial last block can't be deduped).
            if len(token_ids) == self.block_size:
                h = self._hash(token_ids, h)
            else:
                h = -1

            # Attempt dedup lookup.
            existing_id = self.hash_to_block_id.get(h, -1)
            if existing_id == -1 or self.blocks[existing_id].token_ids != token_ids:
                cache_miss = True

            if cache_miss:
                # Fresh allocation.
                block_id = self.free_block_ids[0]
                block = self._allocate_block(block_id)
            else:
                # Prefix hit -- reuse existing block.
                seq.num_cached_tokens += self.block_size
                if existing_id in self.used_block_ids:
                    block = self.blocks[existing_id]
                    block.ref_count += 1
                else:
                    block = self._allocate_block(existing_id)
                block_id = existing_id

            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            seq.block_table.append(block_id)

    def deallocate(self, seq):
        """Free all blocks owned by a sequence."""
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq) -> bool:
        """Can we add one more token to this sequence's cache?"""
        # Need a free block only when crossing a block boundary.
        return self.num_free_blocks >= (len(seq) % self.block_size == 1)

    def on_token_appended(self, seq):
        """Update block metadata after appending a token to a sequence."""
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]
        pos = len(seq) % self.block_size

        if pos == 1:
            # Just crossed into a new block -- allocate it.
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            block_table.append(block_id)
        elif pos == 0:
            # Last block is now full -- finalize its hash for future dedup.
            token_ids = seq.block(seq.num_blocks - 1)
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            h = self._hash(token_ids, prefix)
            last_block.update(h, token_ids)
            self.hash_to_block_id[h] = last_block.block_id
