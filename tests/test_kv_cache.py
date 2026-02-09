"""Smoke tests for Sequence, BlockManager, and KVCache."""

import torch

from edict.config import BLOCK_SIZE
from edict.scheduler import Sequence, SequenceStatus
from edict.kv_cache import BlockManager, KVCache


def test_sequence_basics():
    seq = Sequence([1, 2, 3], max_new_tokens=10)
    assert len(seq) == 3
    assert seq.num_blocks == 1
    assert seq.last_token == 3
    assert seq.num_completion_tokens == 0
    assert seq.last_block_num_tokens == 3

    seq.append_token(4)
    assert len(seq) == 4
    assert seq.last_token == 4
    assert seq.num_completion_tokens == 1
    print("  sequence basics: ok")


def test_sequence_temperature():
    seq = Sequence([1, 2, 3], temperature=0.7)
    assert seq.temperature == 0.7

    seq2 = Sequence([1, 2, 3])
    assert seq2.temperature == 1.0  # default
    print("  sequence temperature: ok")


def test_block_manager_allocate_and_free():
    mgr = BlockManager(num_blocks=10)
    tokens = list(range(BLOCK_SIZE + 1))  # spans 2 blocks
    seq = Sequence(tokens, max_new_tokens=50)

    expected_blocks = (len(tokens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    assert expected_blocks == 2
    assert mgr.can_allocate(seq)
    mgr.allocate(seq)
    assert len(seq.block_table) == expected_blocks
    assert mgr.num_free_blocks == 10 - expected_blocks

    mgr.deallocate(seq)
    assert mgr.num_free_blocks == 10
    assert seq.block_table == []
    print("  allocate/free: ok")


def test_block_manager_prefix_dedup():
    mgr = BlockManager(num_blocks=10)

    # Two sequences sharing a full-block prefix.
    shared_prefix = list(range(BLOCK_SIZE))
    seq_a = Sequence(shared_prefix + [9999], max_new_tokens=10)
    seq_b = Sequence(shared_prefix + [8888], max_new_tokens=10)

    mgr.allocate(seq_a)  # 2 blocks: full prefix block + 1-token block
    assert len(seq_a.block_table) == 2
    free_after_a = mgr.num_free_blocks

    mgr.allocate(seq_b)  # Should reuse the prefix block
    assert len(seq_b.block_table) == 2
    assert seq_b.num_cached_tokens == BLOCK_SIZE  # prefix was cached
    # Shared block + 1 new block for seq_b's tail = only 1 new block used.
    assert mgr.num_free_blocks == free_after_a - 1
    # First block should be the same physical block.
    assert seq_a.block_table[0] == seq_b.block_table[0]

    mgr.deallocate(seq_b)
    # Shared block still held by seq_a (ref_count > 0), only seq_b's tail freed.
    assert mgr.num_free_blocks == free_after_a

    mgr.deallocate(seq_a)
    assert mgr.num_free_blocks == 10
    print("  prefix dedup: ok")


def test_block_manager_append():
    mgr = BlockManager(num_blocks=10)
    # Start with fewer tokens than BLOCK_SIZE so we can test crossing the boundary.
    initial_len = max(1, BLOCK_SIZE - 2)
    seq = Sequence(list(range(initial_len)), max_new_tokens=500)
    mgr.allocate(seq)
    initial_blocks = len(seq.block_table)
    assert initial_blocks == 1

    # Append tokens up to exactly BLOCK_SIZE.
    for i in range(BLOCK_SIZE - initial_len):
        seq.append_token(1000 + i)
        assert mgr.can_append(seq)
        mgr.on_token_appended(seq)

    assert len(seq) == BLOCK_SIZE
    assert len(seq.block_table) == initial_blocks

    # One more token crosses into a new block.
    seq.append_token(9999)
    assert mgr.can_append(seq)
    mgr.on_token_appended(seq)
    assert len(seq.block_table) == initial_blocks + 1

    mgr.deallocate(seq)
    assert mgr.num_free_blocks == 10
    print("  append across block boundary: ok")


def test_kv_cache_allocation():
    cache = KVCache(
        num_layers=2,
        num_kv_heads=4,
        head_dim=64,
        dtype=torch.float16,
        gpu_memory_utilization=0.1,  # small for test
    )
    assert cache.num_blocks > 0
    assert cache.num_pages == cache.num_blocks * BLOCK_SIZE
    # Shape: (2, layers, num_pages, kv_heads, head_dim)
    assert cache.tensor.shape == (2, 2, cache.num_pages, 4, 64)
    # Per-layer NHD view for FlashInfer
    assert cache.k_layer(0).shape == (cache.num_pages, 4, 64)
    print(f"  kv cache: {cache.num_blocks} blocks ({cache.num_pages} pages) on GPU")


if __name__ == "__main__":
    print("Running kv_cache tests...")
    test_sequence_basics()
    test_sequence_temperature()
    test_block_manager_allocate_and_free()
    test_block_manager_prefix_dedup()
    test_block_manager_append()
    test_kv_cache_allocation()
    print("\nAll tests passed.")
