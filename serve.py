"""
edict server — pure HTTP transport over AsyncEngine.

All engine logic (generation loop, tokenization, detokenization, token
routing) lives in AsyncEngine. This file is just FastAPI endpoints.

Usage:
  uv run python serve.py
  curl http://localhost:8000/v1/completions \
       -H 'Content-Type: application/json' \
       -d '{"prompt":"Hello","max_tokens":64,"stream":true}'
"""

import asyncio
import json
import os

import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer

from edict.engine import AsyncEngine, setup_engine

app = FastAPI(title="edict")
engine: AsyncEngine | None = None
model_name: str = ""


class CompletionRequest(BaseModel):
    prompt: str | None = None
    prompt_token_ids: list[int] | None = None
    max_tokens: int = 256
    temperature: float = 0.6
    stream: bool = False
    ignore_eos: bool = False


@app.post("/v1/completions")
async def completions(req: CompletionRequest):
    if req.prompt_token_ids is not None:
        token_ids = req.prompt_token_ids
        gen = engine.generate_from_ids(token_ids, req.max_tokens, req.temperature, req.ignore_eos)
    else:
        token_ids = None
        gen = engine.generate(req.prompt, req.max_tokens, req.temperature, req.ignore_eos)

    if req.stream:
        async def sse():
            n_tokens = 0
            async for delta in gen:
                n_tokens += 1
                yield f"data: {json.dumps({'text': delta})}\n\n"
            usage = {"completion_tokens": n_tokens}
            if token_ids is not None:
                usage["prompt_tokens"] = len(token_ids)
            yield f"data: {json.dumps({'done': True, 'usage': usage})}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(sse(), media_type="text/event-stream")

    text = ""
    n_tokens = 0
    async for delta in gen:
        text += delta
        n_tokens += 1
    usage = {"completion_tokens": n_tokens}
    if token_ids is not None:
        usage["prompt_tokens"] = len(token_ids)
    return {"text": text, "usage": usage}


@app.get("/v1/models")
async def models():
    return {"data": [{"id": model_name}]}


@app.get("/health")
async def health():
    return {"status": "ok"}


async def main():
    global engine, model_name

    model_path = os.environ.get("MODEL", "Qwen/Qwen3-0.6B")
    tp_size = int(os.environ.get("TP_SIZE", "1"))
    port = int(os.environ.get("PORT", "8000"))
    model_name = model_path

    print(f"Setting up TP={tp_size}...")
    inference, info = await setup_engine(model_path, tp_size=tp_size)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    engine = AsyncEngine(inference, tokenizer)
    print(f"Model loaded: {info}")
    print(f"Starting server on port {port}...")

    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
