# Benchmark Progress

All benchmarks: Qwen3-0.6B, 256 sequences, random input/output lengths 100-1024, seed(0).

## Offline Throughput (bench_throughput.py)

Direct actor calls, no HTTP overhead. Measures raw engine throughput.

```
Hardware                    edict       mini-sglang     ratio
─────────────────────────────────────────────────────────────
NVIDIA H200 (Hopper)        12,941       21,772         0.59x
RTX PRO 6000 (Blackwell)   ~13,500       ~9,700         1.39x
```

**Why the reversal?** Attention kernel, not scheduling. mini-sglang uses a hybrid
backend: FlashAttention for prefill + FlashInfer for decode. FA is heavily optimized
on Hopper (H200); FlashInfer wins on Blackwell. edict uses FlashInfer for both.

## Online Throughput (bench_serving.py)

HTTP requests to serve.py, all 256 requests sent concurrently with streaming.

```
                        H200
────────────────────────────
Throughput              4,645 tok/s
vs offline              36% (64% overhead)

TTFT    p50=5.7s   p90=17.5s   p99=19.3s
TPOT    p50=17ms   p90=21ms    p99=21ms
E2E     p50=17.2s  p90=26.1s   p99=28.3s
ITL     p50=16ms   p90=30ms    p99=40ms
```

**Why 64% overhead?** `mesh_call` is synchronous — blocks the asyncio event loop
during each ~10ms GPU step. All HTTP I/O (SSE writes, request parsing) stalls until
the step completes. Fix: run mesh_call in a thread pool or use async actor calls.

## Offline Throughput History

```
Version                             tok/s      change
──────────────────────────────────────────────────────
Initial (2-actor, no CUDA graphs)   ~1,900       —
+ CUDA graphs                       ~2,000      +5%
+ Scheduler merge (1-actor)         ~12,000     +6x
+ BLOCK_SIZE 256→8                  ~13,100      +9%
+ Blackwell (RTX PRO 6000)         ~13,500      +3%
→ H200 (current machine)            12,941      -4%
```

The 6x jump from scheduler merge came from eliminating 3 actor roundtrips per step
(~2ms overhead) and enabling the unified extend model (mixed prefill+decode batches).

## Per-Step Latency (bench.py, H200)

```
Step (schedule+forward+postprocess):
  median=10.6ms  mean=10.6ms  min=10.2ms  max=12.7ms

Actor ping round-trip:  ~0.4ms
Actor overhead / step:  ~4%
```
