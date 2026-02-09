"""Centralized configuration constants for edict."""


# KV cache block size (tokens per block).
BLOCK_SIZE = 8

# FlashInfer workspace buffer size (bytes).
FLASHINFER_WORKSPACE_BYTES = 256 * 1024 * 1024  # 256 MB


class SchedulerConfig:
    def __init__(
        self,
        max_num_seqs: int = 256,
        max_num_batched_tokens: int = 8192,
        max_prefill_tokens: int = 8192,  # Cap per-request prefill chunk size
        eos_token_id: int = 151643,  # Qwen3 default
    ):
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_prefill_tokens = max_prefill_tokens
        self.eos_token_id = eos_token_id
