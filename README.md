# edict

An LLM inference engine built on [Monarch](https://github.com/pytorch-labs/monarch)'s distributed actor primitives. Paged KV cache, continuous batching, CUDA graphs, tensor parallelism, and an HTTP serving layer -- all in ~1500 lines of Python.

Currently runs Qwen3-0.6B. ~13k tok/s offline on a single GPU.
See [docs/benchmarks.md](docs/benchmarks.md) for detailed numbers across hardware.

## Architecture

Three layers, each independently swappable:

```
  HTTP clients
       |
  [ serve.py ]            Transport: FastAPI, SSE streaming
       |
  [ AsyncEngine ]         Orchestration: tokenize, route tokens, detokenize
       |
  [ InferenceActor ]      Execution: schedule + forward + postprocess
       |                  (owns ModelRunner + Scheduler, co-located on GPU)
   GPU (CUDA)
```

**Single-actor design**: InferenceActor owns both the model and the scheduler.
One actor call per step does schedule + forward + postprocess. The Batch never
crosses the actor boundary -- eliminates serialization overhead.

**Unified extend model**: no separate prefill/decode phases. Everything is an extend.
A prefill chunk extends by N tokens, a decode step extends by 1 token. One batch type,
one token budget. Mixed batches use FlashInfer's prefill wrapper (variable Q lengths),
pure decode batches use CUDA graphs.

## Quick Start

```bash
# Generate text (single GPU)
uv run python main.py

# Tensor parallel (2 GPUs)
TP_SIZE=2 uv run python main.py

# HTTP server
uv run python serve.py

# Benchmarks
uv run python bench_throughput.py          # Offline throughput (direct actor calls)
uv run python bench_serving.py             # Online throughput (HTTP, requires serve.py running)
uv run python bench.py                     # Per-step latency breakdown
```

## API

### POST /v1/completions

```json
{
  "prompt": "What is 2+2?",
  "max_tokens": 64,
  "temperature": 0.6,
  "stream": false,
  "ignore_eos": false,
  "prompt_token_ids": null
}
```

`prompt` or `prompt_token_ids` (mutually exclusive). When `prompt_token_ids` is provided,
chat template and tokenization are skipped.

**Non-streaming response:**
```json
{"text": "...", "usage": {"prompt_tokens": 10, "completion_tokens": 64}}
```

**Streaming response** (SSE):
```
data: {"text": "Hello"}
data: {"text": " world"}
data: {"done": true, "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
data: [DONE]
```

### GET /v1/models

```json
{"data": [{"id": "Qwen/Qwen3-0.6B"}]}
```

## Project Structure

```
edict/
  edict/
    config.py            # BLOCK_SIZE, SchedulerConfig
    engine.py            # mesh_call, setup_engine, run_loop, AsyncEngine
    inference_actor.py   # Monarch actor: owns ModelRunner + Scheduler
    scheduler.py         # Scheduler, Sequence, Batch (plain Python, not an actor)
    kv_cache.py          # KVCache (GPU tensor), BlockManager (allocation, prefix dedup)
    model_runner.py      # ModelRunner, CUDAGraphRunner, FlashInfer wrappers
    model/
      qwen3.py           # Qwen3ForCausalLM + weight loading
      attention.py        # Attention + Triton KV store kernel + StepContext
      layers.py           # RMSNorm, SiluAndMul, Sampler, RotaryEmbedding
      parallel.py         # TP layers: Column/Row/QKV parallel, VocabParallel, ParallelLMHead
  main.py                # CLI: generate text from prompts
  serve.py               # HTTP server (FastAPI)
  bench.py               # Per-step latency benchmark
  bench_throughput.py    # Offline throughput benchmark (direct actor calls)
  bench_serving.py       # Online throughput benchmark (HTTP)
  tests/
    test_kv_cache.py     # Sequence, BlockManager, KVCache smoke tests
```

## Key Design Decisions

**Actors at distribution boundaries only.** The scheduler is a plain Python class
inside the actor, not a separate actor. Actors belong where processes split:
TP ranks, PP stages, PD disaggregation.

**The controller is the value of the actor model.** A single Python program
orchestrates everything. PP scheduling, PD disaggregation, RL loops become
sequential Python calling actors. No complex distributed state machines.

**Decode-first scheduling.** Running sequences (decode) get priority over new
sequences (prefill). This bounds inter-token latency at the cost of slightly
higher time-to-first-token for new requests.
