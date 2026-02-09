"""
Engine utilities and AsyncEngine — the high-level async API for edict.

Two APIs:
  - Low-level (batch scripts): mesh_call, setup_engine, run_loop
  - High-level (serving):      AsyncEngine.generate() → AsyncGenerator[str]
"""

import asyncio
from collections.abc import AsyncGenerator

from monarch.actor import this_host
from monarch.spmd import setup_torch_elastic_env_async

from edict.config import SchedulerConfig
from edict.inference_actor import InferenceActor


# ---------------------------------------------------------------------------
# Low-level API (used by main.py, bench.py, bench_throughput.py)
# ---------------------------------------------------------------------------


def mesh_call(method, *args, **kwargs):
    """Call an ActorMesh endpoint and return rank 0's result."""
    return list(method.call(*args, **kwargs).get().values())[0]


async def setup_engine(model_path, tp_size=1, scheduler_config=None, enforce_eager=False):
    """Create mesh, load model + scheduler inside one actor.

    Returns (inference_mesh, info_dict).
    """
    gpu_mesh = this_host().spawn_procs(per_host={"gpus": tp_size})
    await setup_torch_elastic_env_async(gpu_mesh)

    inference = gpu_mesh.spawn("inference", InferenceActor)
    config = scheduler_config or SchedulerConfig()
    info = mesh_call(inference.load_model, model_path, "float16", config, enforce_eager)

    return inference, info


async def run_loop(inference, on_step=None):
    """Run generation loop until done. Returns step count.

    on_step(step, step_info) is called after each step if provided.
    step_info is a dict with 'seq_count' and 'extend_lens'.
    """
    step = 0
    while not mesh_call(inference.is_done):
        step_info = mesh_call(inference.step)
        if step_info is None:
            continue
        step += 1
        if on_step:
            on_step(step, step_info)
    return step


# ---------------------------------------------------------------------------
# High-level API (used by serve.py)
# ---------------------------------------------------------------------------


class IncrementalDetokenizer:
    """Decode tokens one at a time, emitting only the new text delta.

    Re-decodes the full token list each time to handle multi-byte
    characters and subword merges correctly.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.token_ids: list[int] = []
        self.prev_text = ""

    def add(self, token_id: int) -> str:
        self.token_ids.append(token_id)
        text = self.tokenizer.decode(self.token_ids, skip_special_tokens=True)
        delta = text[len(self.prev_text) :]
        self.prev_text = text
        return delta


class AsyncEngine:
    """High-level async API over InferenceActor.

    Turns the low-level step-based actor into one async generator per
    request. Owns the generation loop, tokenization, incremental
    detokenization, and per-request token routing.

    Usage:
        engine = AsyncEngine(inference_mesh, tokenizer)
        async for delta in engine.generate("What is 2+2?"):
            print(delta, end="")
    """

    def __init__(self, inference, tokenizer):
        self.inference = inference
        self.tokenizer = tokenizer
        self.pending: dict[int, asyncio.Queue] = {}
        self._loop_task = asyncio.create_task(self._generation_loop())

    async def generate(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.6,
        ignore_eos: bool = False,
    ) -> AsyncGenerator[str]:
        """Tokenize, generate, detokenize. Yields text deltas."""
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        token_ids = self.tokenizer.encode(text)
        async for delta in self.generate_from_ids(token_ids, max_tokens, temperature, ignore_eos):
            yield delta

    async def generate_from_ids(
        self, token_ids: list[int], max_tokens: int = 256, temperature: float = 0.6,
        ignore_eos: bool = False,
    ) -> AsyncGenerator[str]:
        """Generate from pre-tokenized input. Yields text deltas."""
        seq_id = mesh_call(
            self.inference.add_request, token_ids, max_tokens, temperature, ignore_eos,
        )

        q: asyncio.Queue[tuple[int, bool]] = asyncio.Queue()
        self.pending[seq_id] = q
        detok = IncrementalDetokenizer(self.tokenizer)

        while True:
            token_id, finished = await q.get()
            yield detok.add(token_id)
            if finished:
                break

    async def _generation_loop(self):
        """Background task: call step(), route tokens to waiting generators."""
        while True:
            try:
                step_info = mesh_call(self.inference.step)
            except Exception as e:
                import traceback
                traceback.print_exc()
                await asyncio.sleep(0.01)
                continue
            if step_info is None:
                await asyncio.sleep(0.001)
                continue

            for seq_id, token_id, finished in step_info["new_tokens"]:
                q = self.pending.get(seq_id)
                if q is not None:
                    q.put_nowait((token_id, finished))
                    if finished:
                        del self.pending[seq_id]

            await asyncio.sleep(0)
