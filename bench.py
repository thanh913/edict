"""
Benchmark: per-step latency breakdown.

Measures per-step latency and actor round-trip overhead via a no-op ping endpoint.

Usage:
  TP_SIZE=1 uv run python bench.py
  TP_SIZE=2 uv run python bench.py
"""

import asyncio
import os
import statistics
import time

from transformers import AutoTokenizer

from edict.engine import mesh_call, setup_engine, run_loop


async def main():
    model_path = "Qwen/Qwen3-0.6B"
    tp_size = int(os.environ.get("TP_SIZE", "1"))
    max_new_tokens = 64

    prompts = [
        "What is 2+2?",
        "Explain the concept of tensor parallelism in distributed deep learning.",
        "Write a detailed explanation of how paged attention works in modern LLM inference engines, including the key-value cache management, block tables, and memory allocation strategies.",
        "What is Python?",
    ]

    # --- Setup ---
    print(f"Setting up TP={tp_size}...")
    inference, info = await setup_engine(model_path, tp_size=tp_size)
    print(f"Model loaded: {info}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # --- Warmup ---
    print("Warming up...")
    warmup_msgs = [{"role": "user", "content": "Hi"}]
    warmup_text = tokenizer.apply_chat_template(warmup_msgs, tokenize=False, add_generation_prompt=True)
    warmup_ids = tokenizer.encode(warmup_text)
    mesh_call(inference.add_request, warmup_ids, max_new_tokens=8, temperature=0.6)
    await run_loop(inference)
    mesh_call(inference.get_results)
    print("Warmup done.\n")

    # --- Ping: measure actor round-trip overhead ---
    num_pings = 100
    ping_times = []
    for _ in range(num_pings):
        t0 = time.perf_counter()
        mesh_call(inference.ping)
        t1 = time.perf_counter()
        ping_times.append(t1 - t0)

    # --- Benchmark: timed generation ---
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        token_ids = tokenizer.encode(text)
        mesh_call(inference.add_request, token_ids, max_new_tokens=max_new_tokens, temperature=0.6)

    step_times = []
    is_done_times = []
    extend_steps = []
    decode_steps = []

    total_start = time.perf_counter()
    step = 0

    while True:
        t_done_start = time.perf_counter()
        done = mesh_call(inference.is_done)
        t_done_end = time.perf_counter()
        is_done_times.append(t_done_end - t_done_start)
        if done:
            break

        t0 = time.perf_counter()
        step_info = mesh_call(inference.step)
        t1 = time.perf_counter()

        if step_info is None:
            continue

        step_times.append(t1 - t0)
        has_prefill = any(el > 1 for el in step_info["extend_lens"])
        if has_prefill:
            extend_steps.append(t1 - t0)
        else:
            decode_steps.append(t1 - t0)
        step += 1

    total_time = time.perf_counter() - total_start

    # Collect results.
    results = mesh_call(inference.get_results)
    total_output_tokens = sum(len(tids) for _, tids in results)
    total_prompt_tokens = sum(len(tokenizer.encode(
        tokenizer.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
    )) for p in prompts)

    # --- Report ---
    print(f"{'=' * 65}")
    print(f"  BENCHMARK RESULTS — TP={tp_size}")
    print(f"{'=' * 65}")
    print(f"  Prompts: {len(prompts)}, Max new tokens: {max_new_tokens}")
    print(f"  Prompt tokens: {total_prompt_tokens}, Output tokens: {total_output_tokens}")
    print(f"  Total steps: {step} ({len(extend_steps)} extend + {len(decode_steps)} decode)")
    print(f"  Total time: {total_time * 1000:.1f} ms")
    print(f"  Throughput: {total_output_tokens / total_time:.1f} tok/s")
    print()

    def report(name, times):
        if not times:
            return
        avg = statistics.mean(times)
        med = statistics.median(times)
        print(f"  {name}: (n={len(times)})")
        print(f"    mean={avg * 1000:.2f} ms, median={med * 1000:.2f} ms, "
              f"min={min(times) * 1000:.2f} ms, max={max(times) * 1000:.2f} ms")
        if len(times) > 1:
            print(f"    stdev={statistics.stdev(times) * 1000:.2f} ms, "
                  f"total={sum(times) * 1000:.1f} ms ({sum(times) / total_time * 100:.1f}%)")

    report("Extend steps (schedule+forward+postprocess)", extend_steps)
    report("Decode steps (schedule+forward+postprocess)", decode_steps)
    report("is_done check", is_done_times)

    # Ping results.
    print(f"\n  Actor ping round-trip: (n={num_pings})")
    print(f"    mean={statistics.mean(ping_times) * 1000:.2f} ms, "
          f"median={statistics.median(ping_times) * 1000:.2f} ms, "
          f"min={min(ping_times) * 1000:.2f} ms, max={max(ping_times) * 1000:.2f} ms")

    # Summary.
    compute = sum(step_times)
    overhead = sum(is_done_times)
    ping_median = statistics.median(ping_times)

    print(f"\n  --- Summary ---")
    print(f"  Steps (schedule+compute+postprocess): {compute * 1000:.1f} ms ({compute / total_time * 100:.1f}%)")
    print(f"  is_done overhead:                     {overhead * 1000:.1f} ms ({overhead / total_time * 100:.1f}%)")
    print(f"  Actor ping round-trip:                {ping_median * 1000:.2f} ms")
    if decode_steps:
        decode_median = statistics.median(decode_steps)
        print(f"  Decode step median:                   {decode_median * 1000:.2f} ms")
        print(f"  Actor overhead / decode step:         {ping_median / decode_median * 100:.1f}%")
    print()

    for seq_id, tids in results:
        text = tokenizer.decode(tids, skip_special_tokens=True)
        print(f"  Seq {seq_id}: {len(tids)} tok — {text[:80]}...")
    print()


if __name__ == "__main__":
    asyncio.run(main())
