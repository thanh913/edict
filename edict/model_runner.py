"""
ModelRunner: owns model, KV cache, CUDA graphs, and FlashInfer wrappers.

Pure inference logic — no actor concerns. The InferenceActor is a thin
shell that delegates to this class.

Two execution paths:
  1. Extend path: unified prefill+decode using BatchPrefillWithPagedKVCacheWrapper.
     Handles variable Q lengths (N tokens for prefill chunk, 1 for decode).
  2. Decode fast path: CUDA graphs with BatchDecodeWithPagedKVCacheWrapper.
     Used only when all sequences extend by exactly 1 token.
"""

from typing import NamedTuple

import torch
from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
from flashinfer.decode import (
    BatchDecodeWithPagedKVCacheWrapper,
    CUDAGraphBatchDecodeWithPagedKVCacheWrapper,
)

from edict.config import BLOCK_SIZE, FLASHINFER_WORKSPACE_BYTES
from edict.model.attention import set_context
from edict.model.parallel import get_tp_size
from edict.kv_cache import KVCache, build_page_indices_batch


# -- data types ---------------------------------------------------------------

class DecodeTensors(NamedTuple):
    """CPU tensors produced by _prepare_decode_tensors. Consumed by graph or eager path."""
    input_ids: torch.Tensor      # (bs,) long
    positions: torch.Tensor      # (bs,) long
    slot_mapping: torch.Tensor   # (bs,) int32
    page_indices: torch.Tensor   # (total_pages,) int32
    kv_indptr: torch.Tensor      # (bs+1,) int32


# -- CUDA graph capture/replay -----------------------------------------------

def _graph_batch_sizes(max_bs: int) -> list[int]:
    """Batch sizes to capture: [1, 2, 4, 8, 16, 24, ..., max_bs]."""
    sizes = [1, 2, 4]
    sizes.extend(range(8, max_bs + 1, 8))
    return sorted(set(s for s in sizes if s <= max_bs))


class CUDAGraphRunner:
    """Captures and replays CUDA graphs for decode steps.

    Pre-allocates GPU buffers for inputs, FlashInfer metadata, and outputs.
    At decode time, ModelRunner builds CPU tensors via _prepare_decode_tensors(),
    then calls copy_and_replay() which pads them, copies to GPU, and replays.
    """

    def __init__(
        self,
        model,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        max_bs: int = 256,
        max_seq_len: int = 4096,
    ):
        self.model = model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype
        self.max_bs = max_bs

        vocab_size = model.config.vocab_size
        max_total_pages = max_bs * max_seq_len

        # Pre-allocated input tensors (updated in-place before replay).
        self.input_ids = torch.zeros(max_bs, dtype=torch.long, device="cuda")
        self.positions = torch.zeros(max_bs, dtype=torch.long, device="cuda")
        self.slot_mapping = torch.zeros(max_bs, dtype=torch.int32, device="cuda")

        # Pre-allocated FlashInfer bound buffers.
        self.kv_indptr = torch.zeros(max_bs + 1, dtype=torch.int32, device="cuda")
        self.kv_indices = torch.zeros(max_total_pages, dtype=torch.int32, device="cuda")
        self.last_page_len = torch.ones(max_bs, dtype=torch.int32, device="cuda")

        # Pre-allocated output (model writes here during graph replay).
        self.logits = torch.empty(max_bs, vocab_size, dtype=torch.float32, device="cuda")

        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.graph_wrappers: dict[int, CUDAGraphBatchDecodeWithPagedKVCacheWrapper] = {}
        self.graph_bs_list = _graph_batch_sizes(max_bs)

    def capture(self, verbose: bool = True):
        """Capture CUDA graphs for all batch sizes."""
        workspace = torch.empty(
            FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda"
        )

        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        if verbose:
            print(f"Capturing CUDA graphs for {len(self.graph_bs_list)} batch sizes: {self.graph_bs_list}")

        pool = None
        for bs in reversed(self.graph_bs_list):
            wrapper = CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
                workspace,
                indptr_buffer=self.kv_indptr[: bs + 1],
                indices_buffer=self.kv_indices,
                last_page_len_buffer=self.last_page_len[:bs],
                kv_layout="NHD",
            )

            # Dummy data: each seq has 1 page at index 0.
            self.kv_indptr[: bs + 1].copy_(
                torch.arange(bs + 1, dtype=torch.int32, device="cuda")
            )
            self.kv_indices[:bs] = 0
            self.input_ids[:bs] = 0
            self.positions[:bs] = 0
            self.slot_mapping[:bs] = 0

            wrapper.plan(
                indptr=self.kv_indptr[: bs + 1],
                indices=self.kv_indices[:bs],
                last_page_len=self.last_page_len[:bs],
                num_qo_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                page_size=1,
                q_data_type=self.dtype,
                kv_data_type=self.dtype,
            )

            set_context(
                slot_mapping=self.slot_mapping[:bs],
                decode_wrapper=wrapper,
            )

            # Warmup (triggers torch.compile, populates caches).
            with torch.inference_mode():
                hidden = self.model(self.input_ids[:bs], self.positions[:bs])
                self.logits[:bs] = self.model.compute_logits(hidden)

            # Capture.
            graph = torch.cuda.CUDAGraph()
            with torch.inference_mode():
                with torch.cuda.graph(graph, pool=pool):
                    hidden = self.model(self.input_ids[:bs], self.positions[:bs])
                    self.logits[:bs] = self.model.compute_logits(hidden)

            if pool is None:
                pool = graph.pool()

            self.graphs[bs] = graph
            self.graph_wrappers[bs] = wrapper

        if verbose:
            print(f"CUDA graph capture complete ({len(self.graphs)} graphs)")

    def pad_bs(self, bs: int) -> int | None:
        """Find smallest captured batch size >= bs."""
        for captured in self.graph_bs_list:
            if captured >= bs:
                return captured
        return None

    def can_run(self, batch_size: int) -> bool:
        return self.pad_bs(batch_size) is not None

    @torch.inference_mode()
    def copy_and_replay(self, tensors: DecodeTensors, padded_bs: int) -> torch.Tensor:
        """Copy pre-built CPU tensors to graph buffers, replay, return logits."""
        bs = len(tensors.input_ids)

        # Pad CPU tensors to match graph batch size.
        input_ids = torch.zeros(padded_bs, dtype=torch.long)
        input_ids[:bs] = tensors.input_ids

        positions = torch.zeros(padded_bs, dtype=torch.long)
        positions[:bs] = tensors.positions

        slot_mapping = torch.full((padded_bs,), -1, dtype=torch.int32)
        slot_mapping[:bs] = tensors.slot_mapping

        padded_indptr = torch.zeros(padded_bs + 1, dtype=torch.int32)
        padded_indptr[:bs + 1] = tensors.kv_indptr
        padded_indptr[bs + 1:] = tensors.kv_indptr[-1]

        total_pages = len(tensors.page_indices)

        # Copy to pre-allocated GPU buffers.
        self.input_ids[:padded_bs].copy_(input_ids)
        self.positions[:padded_bs].copy_(positions)
        self.slot_mapping[:padded_bs].copy_(slot_mapping)
        self.kv_indptr[:padded_bs + 1].copy_(padded_indptr)
        self.kv_indices[:total_pages].copy_(tensors.page_indices)

        # Replay.
        self.graphs[padded_bs].replay()
        return self.logits[:bs]


# -- ModelRunner --------------------------------------------------------------

class ModelRunner:

    def load(self, model_path: str, dtype: torch.dtype, enforce_eager: bool = False) -> dict:
        """Load model, create KV cache, capture CUDA graphs. Returns info dict."""
        self.dtype = dtype
        tp_size = get_tp_size()

        # Model (dispatched by architecture).
        self.model = _load_model(model_path, dtype)
        cfg = self.model.config

        # Per-rank head counts.
        self.num_heads = cfg.num_attention_heads // tp_size
        self.num_kv_heads = cfg.num_key_value_heads // tp_size
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        self.num_layers = cfg.num_hidden_layers

        # KV cache.
        self.kv_cache = KVCache(
            num_layers=self.num_layers,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            dtype=dtype,
        )

        # Assign per-layer cache views to attention modules.
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache.k_layer(layer_id)
                module.v_cache = self.kv_cache.v_layer(layer_id)
                layer_id += 1

        # FlashInfer wrappers (reusable across steps).
        workspace = torch.empty(FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device="cuda")
        self.prefill_wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD")
        self.decode_wrapper = BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD")

        # CUDA graph capture.
        if not enforce_eager:
            self.graph_runner = CUDAGraphRunner(
                model=self.model,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                dtype=dtype,
            )
            self.graph_runner.capture()
        else:
            self.graph_runner = None

        return {
            "num_blocks": self.kv_cache.num_blocks,
            "num_pages": self.kv_cache.num_pages,
            "num_layers": self.num_layers,
        }

    # -- public interface -----------------------------------------------------

    def step(self, batch) -> list[int]:
        """Run one step. Returns sampled token IDs (one per sequence)."""
        is_pure_decode = all(el == 1 for el in batch.extend_lens)
        if is_pure_decode:
            return self._run_decode(batch)
        return self._run_extend(batch)

    # -- extend (unified prefill+decode) --------------------------------------

    def _run_extend(self, batch) -> list[int]:
        """Mixed batch: variable Q lengths using prefill wrapper."""
        bs = len(batch.seq_ids)

        # Build slot mapping from flat positions and per-seq block tables.
        slot_mapping = []
        pos_offset = 0
        for i in range(bs):
            for j in range(batch.extend_lens[i]):
                pos = batch.positions[pos_offset + j]
                block_idx = pos // BLOCK_SIZE
                offset = pos % BLOCK_SIZE
                slot_mapping.append(batch.block_tables[i][block_idx] * BLOCK_SIZE + offset)
            pos_offset += batch.extend_lens[i]

        # QO indptr (variable Q lengths per sequence).
        qo_indptr = torch.zeros(bs + 1, dtype=torch.int32)
        for i, el in enumerate(batch.extend_lens):
            qo_indptr[i + 1] = qo_indptr[i] + el

        # KV page indices.
        paged_kv_indices, kv_indptr = build_page_indices_batch(batch.block_tables, batch.kv_lens)

        # To GPU.
        input_ids = torch.tensor(batch.input_ids, dtype=torch.long, device="cuda")
        positions = torch.tensor(batch.positions, dtype=torch.long, device="cuda")
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, device="cuda")
        paged_kv_indices = paged_kv_indices.to(device="cuda")
        last_page_len = torch.ones(bs, dtype=torch.int32)

        # Last token of each sequence's extend (for logit extraction).
        last_token_indices = qo_indptr[1:] - 1

        self.prefill_wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=last_page_len,
            num_qo_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=1,
            causal=True,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

        set_context(
            slot_mapping=slot_mapping,
            prefill_wrapper=self.prefill_wrapper,
            last_token_indices=last_token_indices.to("cuda"),
        )

        logits = self._forward(input_ids, positions)
        temps = torch.tensor(batch.temperatures, dtype=torch.float32, device="cuda")
        return self.model.sampler(logits, temps).tolist()

    # -- decode (CUDA graph fast path) ----------------------------------------

    def _run_decode(self, batch) -> list[int]:
        """Pure decode: all extend_lens == 1. Uses CUDA graphs when possible."""
        tensors = self._prepare_decode_tensors(batch)
        logits = self._dispatch_decode(tensors)
        temps = torch.tensor(batch.temperatures, dtype=torch.float32, device="cuda")
        return self.model.sampler(logits, temps).tolist()

    def _prepare_decode_tensors(self, batch) -> DecodeTensors:
        """Build CPU tensors for decode from unified Batch."""
        bs = len(batch.seq_ids)
        # For pure decode: input_ids and positions are flat, 1 per seq.
        seqlens = [kv for kv in batch.kv_lens]

        page_indices, kv_indptr = build_page_indices_batch(batch.block_tables, seqlens)

        last_blocks = torch.tensor([bt[-1] for bt in batch.block_tables], dtype=torch.int32)
        offsets = torch.tensor(batch.positions, dtype=torch.int32) % BLOCK_SIZE
        slot_mapping = last_blocks * BLOCK_SIZE + offsets

        input_ids = torch.tensor(batch.input_ids, dtype=torch.long)
        positions = torch.tensor(batch.positions, dtype=torch.long)

        return DecodeTensors(input_ids, positions, slot_mapping, page_indices, kv_indptr)

    def _dispatch_decode(self, tensors: DecodeTensors) -> torch.Tensor:
        """Route to CUDA graph or eager decode. Returns logits."""
        bs = len(tensors.input_ids)
        if self.graph_runner is not None and self.graph_runner.can_run(bs):
            return self.graph_runner.copy_and_replay(tensors, self.graph_runner.pad_bs(bs))
        return self._run_eager_decode(tensors)

    def _run_eager_decode(self, tensors: DecodeTensors) -> torch.Tensor:
        """Eager decode: FlashInfer plan + set_context + forward."""
        bs = len(tensors.input_ids)

        input_ids = tensors.input_ids.to(device="cuda")
        positions = tensors.positions.to(device="cuda")
        slot_mapping = tensors.slot_mapping.to(device="cuda")
        paged_kv_indices = tensors.page_indices.to(device="cuda")
        last_page_len = torch.ones(bs, dtype=torch.int32)

        self.decode_wrapper.plan(
            indptr=tensors.kv_indptr,
            indices=paged_kv_indices,
            last_page_len=last_page_len,
            num_qo_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            page_size=1,
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

        set_context(
            slot_mapping=slot_mapping,
            decode_wrapper=self.decode_wrapper,
        )
        return self._forward(input_ids, positions)

    # -- forward --------------------------------------------------------------

    @torch.inference_mode()
    def _forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden = self.model(input_ids, positions)
        return self.model.compute_logits(hidden)


# -- model dispatch -----------------------------------------------------------

def _load_model(model_path: str, dtype: torch.dtype):
    """Load model based on config.json architectures field."""
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(model_path)
    arch = config.architectures[0]

    if arch == "Qwen3ForCausalLM":
        from edict.model.qwen3 import Qwen3ForCausalLM
        return Qwen3ForCausalLM.from_pretrained(model_path, dtype=dtype)
    else:
        raise ValueError(f"Unsupported architecture: {arch}")
