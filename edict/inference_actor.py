"""
InferenceActor: owns model, scheduler, and KV cache.

Single actor per TP rank. The scheduler is a plain Python class co-located
with the GPU — no actor boundary on the hot path (schedule → forward →
postprocess is a local function call chain).

The controller interacts via:
  - add_request(): enqueue a new generation request
  - step(): one complete step (schedule + forward + postprocess)
  - is_done(): check if all requests are finished
  - get_results(): collect generated tokens
"""

import os

import torch
import torch.distributed as dist
from monarch.actor import Actor, endpoint

from edict.config import SchedulerConfig
from edict.model_runner import ModelRunner
from edict.scheduler import Scheduler


class InferenceActor(Actor):

    @endpoint
    def load_model(
        self, model_path: str, dtype_str: str = "float16", config=None, enforce_eager: bool = False,
    ) -> dict:
        # Initialize NCCL if running in a TP mesh.
        if "RANK" in os.environ and not dist.is_initialized():
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            dist.init_process_group(backend="nccl")

        self.runner = ModelRunner()
        info = self.runner.load(model_path, getattr(torch, dtype_str), enforce_eager)

        # Scheduler lives here — same process as GPU, no actor overhead.
        self.scheduler = Scheduler(config or SchedulerConfig(), info["num_blocks"])

        return info

    # -- request management ---------------------------------------------------

    @endpoint
    def add_request(self, token_ids: list[int], max_new_tokens: int = 256, temperature: float = 0.6, ignore_eos: bool = False):
        return self.scheduler.add_request(token_ids, max_new_tokens, temperature, ignore_eos)

    @endpoint
    def step(self) -> dict | None:
        """One complete step: schedule + forward + postprocess.

        Returns step info dict, or None if done/nothing to schedule.
        """
        if self.scheduler.is_done():
            return None
        batch = self.scheduler.schedule()
        if batch is None:
            return None
        token_ids = self.runner.step(batch)
        new_tokens = self.scheduler.postprocess(token_ids)
        return {
            "seq_count": len(batch.seq_ids),
            "extend_lens": batch.extend_lens,
            "new_tokens": new_tokens,
        }

    @endpoint
    def is_done(self) -> bool:
        return self.scheduler.is_done()

    @endpoint
    def get_results(self) -> list[tuple[int, list[int]]]:
        return self.scheduler.get_results()

    # -- profiling ------------------------------------------------------------

    @endpoint
    def ping(self) -> int:
        """No-op endpoint for measuring actor round-trip overhead."""
        return 0

    @endpoint
    def start_profile(self) -> int:
        """Start torch.profiler inside the actor process (where GPU work happens)."""
        import torch.profiler
        self._profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
        )
        self._profiler.__enter__()
        return 0

    @endpoint
    def stop_profile(self, trace_path: str = "trace.json") -> str:
        """Stop profiler and export Chrome trace."""
        self._profiler.__exit__(None, None, None)
        self._profiler.export_chrome_trace(trace_path)
        path = os.path.abspath(trace_path)
        self._profiler = None
        return path
