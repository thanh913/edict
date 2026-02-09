"""
Throughput benchmark — same workload as nano-vllm and mini-sglang bench.py.

256 sequences, random input/output lengths (100-1024), temperature=0.6, ignore_eos.
Matches the reference workload for apples-to-apples comparison.

Usage:
  TP_SIZE=1 uv run python bench_throughput.py
  TP_SIZE=1 uv run python bench_throughput.py --profile
"""

import argparse
import asyncio
import os
import statistics
import time
from random import randint, seed

from edict.config import SchedulerConfig
from edict.engine import mesh_call, setup_engine, run_loop


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="Capture torch.profiler trace")
    parser.add_argument("--profile-steps", type=int, default=5, help="Number of steps to profile")
    parser.add_argument("--profile-start", type=int, default=50, help="Step at which to start profiling")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B", help="Model path or HF ID")
    args = parser.parse_args()

    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_output_len = 1024

    model_path = args.model
    tp_size = int(os.environ.get("TP_SIZE", "1"))

    # Generate workload (same as reference implementations).
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, max_input_len))]
        for _ in range(num_seqs)
    ]
    output_lens = [randint(100, max_output_len) for _ in range(num_seqs)]
    total_input_tokens = sum(len(p) for p in prompt_token_ids)
    total_output_tokens = sum(output_lens)

    print(f"Workload: {num_seqs} seqs, {total_input_tokens} input tok, {total_output_tokens} output tok")

    # --- Setup engine ---
    print(f"Setting up TP={tp_size}...")
    config = SchedulerConfig(eos_token_id=-1)  # ignore_eos
    inference, info = await setup_engine(
        model_path, tp_size=tp_size, scheduler_config=config,
    )
    print(f"Model loaded: {info}")

    # --- Warmup ---
    print("Warming up...")
    mesh_call(inference.add_request, [1, 2, 3], max_new_tokens=8, temperature=0.6)
    await run_loop(inference)
    mesh_call(inference.get_results)
    print("Warmup done.")

    # --- Add benchmark requests ---
    for ids, out_len in zip(prompt_token_ids, output_lens):
        mesh_call(inference.add_request, ids, max_new_tokens=out_len, temperature=0.6)

    # --- Run ---
    print("Running benchmark...")
    profile_active = False

    # Per-step timing (collected during steady-state decode steps 50-150).
    step_times = []
    TIMING_START, TIMING_END = 50, 150

    t_start = time.time()
    step = 0
    while not mesh_call(inference.is_done):
        # Start profiler inside the actor at the right step.
        if args.profile and step == args.profile_start and not profile_active:
            mesh_call(inference.start_profile)
            profile_active = True
            print(f"  Profiler started at step {step}")

        t0 = time.perf_counter()
        step_info = mesh_call(inference.step)
        t1 = time.perf_counter()

        if step_info is None:
            continue
        step += 1

        if TIMING_START <= step <= TIMING_END:
            step_times.append(t1 - t0)

        # Stop profiler after enough steps.
        if profile_active and step >= args.profile_start + args.profile_steps:
            trace_path = mesh_call(inference.stop_profile, "trace.json")
            print(f"  Profiler stopped at step {step}, trace saved to {trace_path}")
            profile_active = False

        if step % 200 == 0:
            elapsed = time.time() - t_start
            print(f"  step {step}, {elapsed:.1f}s elapsed...")

    # If profiler still active (run ended before profile-steps completed).
    if profile_active:
        trace_path = mesh_call(inference.stop_profile, "trace.json")
        print(f"  Profiler stopped at step {step}, trace saved to {trace_path}")

    t_total = time.time() - t_start
    throughput = total_output_tokens / t_total

    print(f"\nTotal: {total_output_tokens}tok, Time: {t_total:.2f}s, Throughput: {throughput:.2f}tok/s")
    print(f"(Input: {total_input_tokens}tok, Steps: {step})")

    # --- Per-step timing report ---
    if step_times:
        n = len(step_times)
        print(f"\n{'=' * 65}")
        print(f"  PER-STEP TIMING (steps {TIMING_START}-{TIMING_END}, n={n})")
        print(f"{'=' * 65}")
        med = statistics.median(step_times) * 1000
        avg = statistics.mean(step_times) * 1000
        mn = min(step_times) * 1000
        mx = max(step_times) * 1000
        print(f"  step (schedule+forward+postprocess):")
        print(f"    median={med:.2f}ms  mean={avg:.2f}ms  min={mn:.2f}ms  max={mx:.2f}ms")
        print()


if __name__ == "__main__":
    asyncio.run(main())
