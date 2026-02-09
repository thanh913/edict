# Monarch Feedback — from building an inference engine

Collected while building edict (LLM inference engine) on Monarch's actor primitives.
Goal: identify where Monarch shines vs struggles for inference workloads.

## API Friction

### 1. `this_proc()` vs `this_host()` — confusing naming
- `this_proc()` returns a ProcMesh (no `spawn_procs` method)
- `this_host()` has `spawn_procs(per_host={"gpus": N})`
- Some docs/examples show `proc.spawn_procs()` which doesn't exist on ProcMesh
- **Suggestion**: clearer naming or a single entry point like `monarch.spawn_gpu_mesh(n)`

### 2. `ValueMesh` not subscriptable
- `.call().get()` returns ValueMesh, not a list
- `result[0]` fails — need `list(result.values())[0]`
- Common pattern: "run on all ranks, take rank 0's result" (every TP user does this)
- **Suggestion**: support `__getitem__` on ValueMesh, or add `.first()` / `.item()` shorthand

### 3. `broadcast()` naming misleads
- In distributed computing, "broadcast" means "send to all and synchronize"
- In Monarch, `broadcast()` is fire-and-forget (no return, no wait)
- `call().get()` is what most users expect "broadcast" to mean
- Caused a real bug: we used `broadcast()` expecting return values
- **Suggestion**: rename to `send_all()` or `fire()`, or make broadcast return a Future

### 4. sync/async endpoint mixing forbidden
- Error: "mixes both async and sync endpoints"
- Legitimate safety concern (sync blocks event loop)
- But painful for inference: need ONE async call (NCCL init via setup_torch_elastic_env)
  followed by many sync calls (forward passes)
- Workaround: move NCCL init out of actor, into main.py via setup_torch_elastic_env_async
- **Suggestion**: `@endpoint(blocking_ok=True)` escape hatch, or allow sync endpoints
  that run in a thread pool alongside async ones

### 5. `setup_torch_elastic_env_async` takes ProcMesh, not actor self
- Not obvious from examples that this is a top-level function
- Older examples show calling it from inside an actor
- **Suggestion**: clearer docs distinguishing "client-side setup" vs "actor-side setup"

## Where Monarch Shines (for inference)

### Typed actor messaging replaces ad-hoc IPC
- nano-vllm: SharedMemory + pickle + mp.Event (fragile, single-host only)
- mini-sglang: ZMQ pub/sub + Gloo broadcast (complex, custom)
- Monarch: `mesh.spawn()` + `.call().get()` (typed, multi-host native)

### Clean scheduler/inference separation
- Scheduler stays as single actor, unaware of TP
- InferenceActor becomes ActorMesh transparently
- Message dispatch: `call_one()` vs `call().get()` — same endpoint code

### Process lifecycle management
- `this_host().spawn_procs()` + `setup_torch_elastic_env_async()` = NCCL in 3 lines
- No mp.Process, no torchrun, no manual MASTER_ADDR/PORT

## Where Monarch Is Neutral

### TP layers are pure PyTorch + NCCL
- parallel.py (all_reduce, all_gather) doesn't use any Monarch primitives
- Monarch just manages process lifecycle; NCCL does actual GPU communication
- Same code would work with torchrun — Monarch adds orchestration, not computation

## Benchmark Results (Qwen3-0.6B, RTX PRO 6000 Blackwell)

### Throughput (256 seqs, seed(0), input 100-1024, output 100-1024)

```
                    edict           mini-sglang
────────────────────────────────────────────────
Throughput          ~13,500 tok/s   ~9,700 tok/s
```

edict is ~1.4x faster (likely due to FlashInfer kernel differences, not scheduling).

### Actor overhead is NOT the bottleneck

After merging the scheduler into InferenceActor (from 2 actors to 1), the overhead
dropped from ~2ms/step (4 actor calls) to <0.4ms/step (1 actor call + is_done check).

Per-step latency benchmark (TP=1, 4 prompts, 64 max tokens):

```
Actor ping round-trip:   0.36 ms
Decode step (median):    ~8 ms
Actor OH / decode step:  ~4%
```

The single-controller actor model does NOT impose meaningful overhead on the
inference hot path. The remaining gap to other engines is purely GPU optimization.

## Open Questions (to explore in PP/PD phases)

1. **RDMA for KV transfer**: can RDMABuffer do zero-copy GPU KV cache transfer between
   prefill and decode actors? How does it compare to NCCL send/recv?
2. **Fault tolerance**: if one TP rank crashes, can `__supervise__` recover the mesh?
   Or does the whole TP group need to restart?
3. **Dynamic batching across mesh**: can the scheduler dynamically adjust batch size
   based on per-rank memory pressure reported via actor messages?
4. **Larger model scaling**: repeat benchmark with 7B+ model to confirm TP speedup
   overcomes NCCL overhead at scale.
