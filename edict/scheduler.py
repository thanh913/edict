"""
Scheduler: manages request lifecycle, batching, and KV cache allocation.

Plain Python class — not an actor. Lives inside InferenceActor, co-located
with the GPU. This eliminates actor roundtrip overhead on the hot path.

Unified "extend" model: every step processes a mixed batch of prefill chunks
and decode tokens. There is no separate prefill/decode phase — everything is
an extend. A prefill chunk extends by N tokens, decode extends by 1 token.

Scheduling order: decode-first (latency-sensitive), then fill remaining
budget with prefill chunks. This guarantees bounded inter-token latency.
"""

from collections import deque
from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
from itertools import count

from edict.config import BLOCK_SIZE, SchedulerConfig
from edict.kv_cache import BlockManager


# ---------------------------------------------------------------------------
# Sequence: tracks a single request's token state and block mapping.
# ---------------------------------------------------------------------------


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    _counter = count()

    def __init__(self, token_ids: list[int], max_new_tokens: int = 256, temperature: float = 1.0, ignore_eos: bool = False):
        self.seq_id = next(Sequence._counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.block_table: list[int] = []
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.ignore_eos = ignore_eos

    # -- length and indexing --

    def __len__(self) -> int:
        return len(self.token_ids)

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def last_token(self) -> int:
        return self.token_ids[-1]

    @property
    def is_finished(self) -> bool:
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self) -> int:
        return len(self) - self.num_prompt_tokens

    @property
    def needs_prefill(self) -> bool:
        return self.num_cached_tokens < self.num_prompt_tokens

    # -- block geometry --

    @property
    def num_blocks(self) -> int:
        return (len(self) + BLOCK_SIZE - 1) // BLOCK_SIZE

    @property
    def num_cached_blocks(self) -> int:
        return self.num_cached_tokens // BLOCK_SIZE

    @property
    def last_block_num_tokens(self) -> int:
        return len(self) - (self.num_blocks - 1) * BLOCK_SIZE

    def block(self, i: int) -> list[int]:
        assert 0 <= i < self.num_blocks
        return self.token_ids[i * BLOCK_SIZE : (i + 1) * BLOCK_SIZE]

    # -- mutation --

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)


# ---------------------------------------------------------------------------
# Unified batch type
# ---------------------------------------------------------------------------


@dataclass
class Batch:
    """Unified batch for mixed prefill chunks + decode tokens.

    Every sequence contributes extend_lens[i] tokens to the batch.
    Decode sequences have extend_lens[i] == 1.
    Prefill chunks have extend_lens[i] == chunk_size.
    """
    seq_ids: list[int]
    extend_lens: list[int]        # tokens to process per seq
    input_ids: list[int]          # flat: all extend tokens concatenated
    positions: list[int]          # flat: all positions concatenated
    block_tables: list[list[int]] # per-seq full block tables
    kv_lens: list[int]            # per-seq total KV length after extend
    temperatures: list[float]


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


class Scheduler:

    def __init__(self, config: SchedulerConfig, num_blocks: int):
        self.config = config
        self.block_manager = BlockManager(num_blocks)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []
        # Per-step tracking for postprocess.
        self._step_seq_ids: list[int] = []
        self._step_extend_lens: list[int] = []

    def add_request(self, token_ids: list[int], max_new_tokens: int = 256, temperature: float = 0.6, ignore_eos: bool = False):
        seq = Sequence(token_ids, max_new_tokens=max_new_tokens, temperature=temperature, ignore_eos=ignore_eos)
        self.waiting.append(seq)
        return seq.seq_id

    def schedule(self) -> Batch | None:
        """Build a mixed batch of decode tokens and prefill chunks."""
        budget = self.config.max_num_batched_tokens
        extends: list[tuple[Sequence, int]] = []  # (seq, extend_len)

        # --- Phase 1: decode (running sequences that are fully prefilled) ---
        new_running: list[Sequence] = []
        for seq in self.running:
            if seq.needs_prefill:
                # Still needs prefill — handled in phase 2.
                new_running.append(seq)
                continue
            if len(extends) >= self.config.max_num_seqs or budget < 1:
                new_running.append(seq)
                continue
            if not self.block_manager.can_append(seq):
                # Preempt: push back to waiting.
                self.block_manager.deallocate(seq)
                seq.status = SequenceStatus.WAITING
                self.waiting.appendleft(seq)
                continue
            self.block_manager.on_token_appended(seq)
            extends.append((seq, 1))
            new_running.append(seq)
            budget -= 1

        # --- Phase 2: prefill chunks ---
        # First: running sequences that need more prefill (priority — already started).
        for seq in new_running:
            if not seq.needs_prefill:
                continue
            if budget <= 0 or len(extends) >= self.config.max_num_seqs:
                break
            remaining = seq.num_prompt_tokens - seq.num_cached_tokens
            chunk_size = min(budget, remaining, self.config.max_prefill_tokens)
            chunk_end = seq.num_cached_tokens + chunk_size
            if not self.block_manager.can_allocate_extend(seq, chunk_end):
                break
            self.block_manager.allocate_for_extend(seq, chunk_end)
            # Dedup may have advanced num_cached_tokens. Recompute.
            actual_extend = chunk_end - seq.num_cached_tokens
            if actual_extend > 0:
                extends.append((seq, actual_extend))
                budget -= actual_extend

        # Then: new sequences from waiting queue.
        while self.waiting and budget > 0 and len(extends) < self.config.max_num_seqs:
            seq = self.waiting[0]
            remaining = seq.num_prompt_tokens - seq.num_cached_tokens
            chunk_size = min(budget, remaining, self.config.max_prefill_tokens)
            if chunk_size <= 0:
                break
            chunk_end = seq.num_cached_tokens + chunk_size
            if not self.block_manager.can_allocate_extend(seq, chunk_end):
                break
            self.waiting.popleft()
            self.block_manager.allocate_for_extend(seq, chunk_end)
            # Dedup may have advanced num_cached_tokens. Recompute.
            actual_extend = chunk_end - seq.num_cached_tokens
            seq.status = SequenceStatus.RUNNING
            new_running.append(seq)
            if actual_extend > 0:
                extends.append((seq, actual_extend))
                budget -= actual_extend

        self.running = new_running

        if not extends:
            return None

        # --- Build batch ---
        return self._build_batch(extends)

    def _build_batch(self, extends: list[tuple[Sequence, int]]) -> Batch:
        seq_ids = []
        extend_lens = []
        all_input_ids: list[int] = []
        all_positions: list[int] = []
        block_tables = []
        kv_lens = []
        temperatures = []

        for seq, extend_len in extends:
            seq_ids.append(seq.seq_id)
            extend_lens.append(extend_len)
            block_tables.append(seq.block_table)
            temperatures.append(seq.temperature)

            if extend_len == 1:
                # Decode: last token at current position.
                all_input_ids.append(seq.last_token)
                all_positions.append(len(seq) - 1)
                kv_lens.append(len(seq))
            else:
                # Prefill chunk: tokens from num_cached_tokens.
                start = seq.num_cached_tokens
                all_input_ids.extend(seq[start : start + extend_len])
                all_positions.extend(range(start, start + extend_len))
                kv_lens.append(start + extend_len)

        # Store for postprocess.
        self._step_seq_ids = seq_ids
        self._step_extend_lens = extend_lens

        return Batch(
            seq_ids=seq_ids,
            extend_lens=extend_lens,
            input_ids=all_input_ids,
            positions=all_positions,
            block_tables=block_tables,
            kv_lens=kv_lens,
            temperatures=temperatures,
        )

    def postprocess(self, token_ids: list[int]) -> list[tuple[int, int, bool]]:
        """Apply generated tokens and return new-token events.

        Returns list of (seq_id, token_id, finished) for each token
        actually appended (excludes mid-prefill chunks).
        """
        new_tokens: list[tuple[int, int, bool]] = []
        id_to_seq = {s.seq_id: s for s in self.running}

        for seq_id, extend_len, token_id in zip(
            self._step_seq_ids, self._step_extend_lens, token_ids,
        ):
            seq = id_to_seq[seq_id]

            # Update prefill progress for prefill chunks.
            if seq.num_cached_tokens < seq.num_prompt_tokens:
                seq.num_cached_tokens += extend_len
                if seq.num_cached_tokens < seq.num_prompt_tokens:
                    # Middle chunk: discard sampled token.
                    continue

            # Decode or last prefill chunk: append token, check finish.
            if seq.num_completion_tokens >= seq.max_new_tokens:
                # Already at limit (e.g. max_new_tokens=0). Finish now.
                finished = True
            else:
                seq.append_token(token_id)
                finished = (
                    (not seq.ignore_eos and token_id == self.config.eos_token_id)
                    or seq.num_completion_tokens >= seq.max_new_tokens
                )
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
            new_tokens.append((seq_id, token_id, finished))

        newly_finished = [s for s in self.running if s.is_finished]
        self.finished.extend(newly_finished)
        self.running = [s for s in self.running if not s.is_finished]
        return new_tokens

    def is_done(self) -> bool:
        return not self.waiting and not self.running

    def get_results(self) -> list[tuple[int, list[int]]]:
        results = []
        for seq in self.finished:
            results.append((seq.seq_id, seq.token_ids[seq.num_prompt_tokens:]))
        self.finished.clear()
        return results
