"""
edict -- inference engine with a single InferenceActor.

The InferenceActor owns model + scheduler, co-located on the GPU.
The controller just adds requests and runs the loop.

Usage:
  Single GPU:  TP_SIZE=1 uv run python main.py   (default)
  Two GPUs:    TP_SIZE=2 uv run python main.py
"""

import asyncio
import os

from transformers import AutoTokenizer

from edict.engine import mesh_call, setup_engine, run_loop


async def main():
    model_path = "Qwen/Qwen3-0.6B"
    tp_size = int(os.environ.get("TP_SIZE", "1"))

    print(f"Setting up TP={tp_size}...")
    inference, info = await setup_engine(model_path, tp_size=tp_size)
    print(f"Model loaded: {info}")

    # Tokenize prompts and add requests.
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    prompts = [
        "What is an actor model in distributed computing? Answer briefly.",
        "Write a haiku about GPUs.",
    ]
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        token_ids = tokenizer.encode(text)
        seq_id = mesh_call(inference.add_request, token_ids, max_new_tokens=128, temperature=0.6)
        print(f"Added request {seq_id}: {prompt[:50]}...")

    # Main generation loop.
    def on_step(step, step_info):
        if step % 20 == 0 or step <= 3:
            has_prefill = any(el > 1 for el in step_info["extend_lens"])
            phase = "extend" if has_prefill else "decode"
            print(f"  step {step} ({phase}, seqs={step_info['seq_count']}, tokens={sum(step_info['extend_lens'])})")

    step = await run_loop(inference, on_step=on_step)

    # Print results.
    results = mesh_call(inference.get_results)
    print(f"\nGeneration complete: {step} steps, {len(results)} results\n")
    for seq_id, token_ids in results:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        print(f"--- Seq {seq_id} ---")
        print(text)
        print()


if __name__ == "__main__":
    asyncio.run(main())
