# Edict Architecture

An LLM inference engine built on [Monarch](https://github.com/pytorch-labs/monarch)'s distributed actor primitives. Single-actor design with paged KV cache, continuous batching, CUDA graphs, and tensor parallelism.

## Directory Structure

```
edict/
├── config.py               # Constants: BLOCK_SIZE=8, SchedulerConfig
├── engine.py               # mesh_call, setup_engine, run_loop, AsyncEngine
├── inference_actor.py      # InferenceActor — owns ModelRunner + Scheduler
├── scheduler.py            # Scheduler (plain class), Sequence, Batch
├── kv_cache.py             # KVCache (GPU tensor) + BlockManager (allocation, prefix dedup)
├── model_runner.py         # ModelRunner, CUDAGraphRunner, FlashInfer wrappers
└── model/
    ├── qwen3.py            # Qwen3ForCausalLM — full model + weight loading
    ├── attention.py        # Attention + Triton store kernel + StepContext
    ├── layers.py           # RMSNorm, SiluAndMul, Sampler, RotaryEmbedding
    └── parallel.py         # TP layers: Column/Row/QKV parallel, VocabParallel, ParallelLMHead
```

## Single-Actor Architecture

InferenceActor owns both the model and the scheduler, co-located on the GPU.
One actor call per step: schedule + forward + postprocess. The Batch never
crosses the actor boundary.

```
Controller (main.py / AsyncEngine)
    │
    │  mesh_call(inference.step)    ← 1 actor call per step
    │
    ▼
┌───────────────────────────────┐
│       InferenceActor          │  (Monarch Actor, 1 per TP rank)
│                               │
│   Scheduler (plain class)     │  schedule() → Batch
│     ├── Sequence states       │
│     ├── Waiting/Running queues│
│     └── BlockManager          │  block allocation, prefix dedup
│                               │
│   ModelRunner                 │  step(batch) → token_ids
│     ├── Qwen3ForCausalLM      │
│     ├── KVCache (GPU tensor)  │
│     ├── FlashInfer wrappers   │
│     └── CUDAGraphRunner       │  captured graphs for decode
│                               │
└───────────────────────────────┘
```

**Why one actor?** The scheduler is CPU-only logic that doesn't need its own process.
Keeping it inside the InferenceActor eliminates 3 actor roundtrips per step (~2ms saved).
Actors belong at distribution boundaries: TP ranks, PP stages, PD disaggregation.

## Main Loop

```python
# Inside InferenceActor.step():
batch = self.scheduler.schedule()       # Pick sequences, allocate KV blocks
token_ids = self.runner.step(batch)     # GPU forward pass + sampling
new_tokens = self.scheduler.postprocess(token_ids)  # Append tokens, check completion
```

All three phases run in a single actor call. The controller sees one `step()` → info dict.

## Unified Extend Model

No separate prefill/decode phases. Everything is an extend:
- Prefill chunk: extends by N tokens (fills KV cache)
- Decode step: extends by 1 token (generates next token)
- One batch type (`Batch`), one token budget, mixed in the same step

Scheduling order: **decode-first** (latency-sensitive), then fill remaining budget
with prefill chunks. This bounds inter-token latency.

Two execution paths based on batch composition:
1. **Mixed batch** (any extend_len > 1): FlashInfer `BatchPrefillWithPagedKVCacheWrapper` — handles variable Q lengths
2. **Pure decode** (all extend_len == 1): CUDA graphs with `BatchDecodeWithPagedKVCacheWrapper` — fast path

## KV Cache

**GPU Tensor Layout:** `(2, num_layers, num_pages, num_kv_heads, head_dim)`
- `2` = K and V
- `num_pages = num_blocks * BLOCK_SIZE` where `BLOCK_SIZE = 8`
- Each layer gets a view: `(num_pages, num_kv_heads, head_dim)` — FlashInfer NHD layout with `page_size=1`

**BlockManager** maps logical blocks (per-sequence) to physical blocks (in the GPU tensor):
- Hash-based prefix deduplication: sequences sharing a common prefix share physical blocks (ref-counted)
- Uses xxhash64 with chained prefix hashing for O(1) block content comparison
- Supports allocate, deallocate, can_append, and on_token_appended operations

**Slot Mapping:** Each token position maps to a flat page index:
```
slot = block_table[pos // BLOCK_SIZE] * BLOCK_SIZE + (pos % BLOCK_SIZE)
```

## Attention

Uses [FlashInfer](https://github.com/flashinfer-ai/flashinfer) for paged KV cache attention:
1. **Triton store kernel** scatters projected K, V into cache at `slot_mapping` positions
2. **FlashInfer plan/run pattern**: ModelRunner calls `wrapper.plan()` with page indices, then each `Attention` layer calls `wrapper.run()` with its Q and shared KV cache views
3. Separate wrappers for extend (`BatchPrefillWithPagedKVCacheWrapper`) and decode (`BatchDecodeWithPagedKVCacheWrapper`)

The `StepContext` global bridges the ModelRunner and model layers — set before each forward pass, read by every `Attention` module.

## Model (Qwen3)

Standard transformer with fused operations:
- **Fused projections**: QKV packed into single linear, gate+up packed into single linear
- **Weight loading**: `packed_modules_mapping` routes HF safetensors shards into fused weights, strips `model.` prefix
- **RoPE**: precomputed cos/sin cache, `@torch.compile`
- **RMSNorm**: fused add+norm variant for residual connections, `@torch.compile`
- **Sampler**: Gumbel-max trick for `@torch.compile`-friendly categorical sampling

## Tensor Parallelism

TP layers in `parallel.py` handle weight sharding at load time:
- `ColumnParallelLinear`: output dim sharded, no communication in forward
- `RowParallelLinear`: input dim sharded, `all_reduce` in forward
- `QKVParallelLinear`: per-head sharding across Q, K, V
- `VocabParallelEmbedding`: vocabulary sharded, `all_reduce` in forward
- `ParallelLMHead`: sharded vocab, `all_gather` for full logits

When `torch.distributed` is not initialized (single GPU), all TP layers fall back to plain behavior.

## Serving Layer

Three-layer design:

```
  HTTP clients
       │
  [ serve.py ]            Transport: FastAPI, SSE streaming
       │
  [ AsyncEngine ]         Orchestration: tokenize, route tokens, detokenize
       │
  [ InferenceActor ]      Execution: schedule + forward + postprocess
```

- **serve.py**: Pure HTTP transport. Routes `/v1/completions` to AsyncEngine.
- **AsyncEngine**: Wraps the step-based actor into `generate(prompt) → AsyncGenerator[str]`. Owns a background `_generation_loop()` that calls `step()` and routes tokens to per-request `asyncio.Queue`s.
- **IncrementalDetokenizer**: Re-decodes full token list each time for correct subword/multi-byte handling.

## Benchmark Results

See [benchmarks.md](benchmarks.md) for full numbers. Summary (Qwen3-0.6B, 256 seqs):

```
                    edict       mini-sglang     hardware
────────────────────────────────────────────────────────
Offline             12,941       21,772         H200 (Hopper)
Offline            ~13,500       ~9,700         RTX PRO 6000 (Blackwell)
Online (HTTP)        4,645         —            H200
```

Performance difference is primarily attention kernel (FA vs FI), not scheduling.
