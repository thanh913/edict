"""
Server-based throughput benchmark — hits the HTTP API for realistic end-to-end measurement.

Same workload as bench_throughput.py: 256 sequences, random input/output lengths (100-1024),
seed(0). Sends all requests concurrently via streaming HTTP, measures throughput + latencies.

Usage:
  Terminal 1: uv run python serve.py
  Terminal 2: uv run python bench_serving.py [--host localhost] [--port 8000]
"""

import argparse
import asyncio
import json
import statistics
import time
from random import randint, seed

import aiohttp


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    token_ids: list[int],
    max_tokens: int,
) -> dict:
    """Send one streaming request. Returns timing + token count."""
    payload = {
        "prompt_token_ids": token_ids,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "stream": True,
        "ignore_eos": True,
    }

    t_send = time.perf_counter()
    t_first = None
    token_times: list[float] = []
    completion_tokens = 0

    async with session.post(url, json=payload) as resp:
        async for line in resp.content:
            line = line.decode().strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()
            if "done" in data:
                completion_tokens = data.get("usage", {}).get("completion_tokens", 0)
                continue

            # Text delta = one token.
            if t_first is None:
                t_first = now
            token_times.append(now)

    t_end = time.perf_counter()

    # Compute per-token latencies (inter-token gaps after first token).
    itl = []
    for i in range(1, len(token_times)):
        itl.append(token_times[i] - token_times[i - 1])

    return {
        "prompt_tokens": len(token_ids),
        "completion_tokens": completion_tokens or len(token_times),
        "ttft": (t_first - t_send) if t_first else 0,
        "e2e": t_end - t_send,
        "tpot": statistics.mean(itl) if itl else 0,
        "itl": itl,
    }


def percentiles(values: list[float]) -> str:
    if not values:
        return "n/a"
    values = sorted(values)
    n = len(values)
    p50 = values[int(n * 0.50)]
    p90 = values[int(n * 0.90)]
    p99 = values[int(n * 0.99)]
    return f"p50={p50 * 1000:.1f}ms  p90={p90 * 1000:.1f}ms  p99={p99 * 1000:.1f}ms"


async def main():
    parser = argparse.ArgumentParser(description="edict serving benchmark")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-seqs", type=int, default=256)
    parser.add_argument("--max-input-len", type=int, default=1024)
    parser.add_argument("--max-output-len", type=int, default=1024)
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    completions_url = f"{base_url}/v1/completions"

    # Same workload as bench_throughput.py.
    seed(0)
    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, args.max_input_len))]
        for _ in range(args.num_seqs)
    ]
    output_lens = [randint(100, args.max_output_len) for _ in range(args.num_seqs)]
    total_input_tokens = sum(len(p) for p in prompt_token_ids)
    expected_output_tokens = sum(output_lens)

    print(f"Workload: {args.num_seqs} seqs, {total_input_tokens} input tok, {expected_output_tokens} expected output tok")

    # Health check.
    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(f"{base_url}/health") as resp:
                if resp.status != 200:
                    print(f"Server not healthy: {resp.status}")
                    return
        except aiohttp.ClientError as e:
            print(f"Cannot connect to server at {base_url}: {e}")
            return

    print(f"Server at {base_url} is healthy. Sending {args.num_seqs} concurrent requests...")

    # Fire all requests concurrently.
    t_start = time.perf_counter()

    async with aiohttp.ClientSession() as session:
        tasks = [
            send_request(session, completions_url, ids, out_len)
            for ids, out_len in zip(prompt_token_ids, output_lens)
        ]
        results = await asyncio.gather(*tasks)

    t_total = time.perf_counter() - t_start

    # Aggregate metrics.
    total_output = sum(r["completion_tokens"] for r in results)
    ttfts = [r["ttft"] for r in results]
    e2es = [r["e2e"] for r in results]
    tpots = [r["tpot"] for r in results if r["tpot"] > 0]
    all_itl = []
    for r in results:
        all_itl.extend(r["itl"])

    throughput = total_output / t_total
    req_throughput = len(results) / t_total

    # Report.
    print(f"\n{'=' * 70}")
    print(f"  SERVING BENCHMARK RESULTS")
    print(f"{'=' * 70}")
    print(f"  Sequences:      {args.num_seqs}")
    print(f"  Input tokens:   {total_input_tokens}")
    print(f"  Output tokens:  {total_output}")
    print(f"  Wall time:      {t_total:.2f}s")
    print(f"  Throughput:     {throughput:.1f} tok/s")
    print(f"  Request rate:   {req_throughput:.1f} req/s")
    print()
    print(f"  TTFT:  {percentiles(ttfts)}")
    print(f"  TPOT:  {percentiles(tpots)}")
    print(f"  E2E:   {percentiles(e2es)}")
    if all_itl:
        print(f"  ITL:   {percentiles(all_itl)}")
    print()


if __name__ == "__main__":
    asyncio.run(main())
