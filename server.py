#!/usr/bin/env python3
"""High-performance embedding server for Marqo-Ecommerce-B (text encoder only).

OpenAI-compatible /v1/embeddings endpoint with:
  - FP16 GPU inference
  - Dynamic request batching across concurrent clients
  - torch.compile() graph optimization
  - uvloop for fast async I/O
"""

import asyncio
import logging
import os
import subprocess
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Union

import numpy as np
import open_clip
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
except ImportError:
    pass

try:
    from fastapi.responses import ORJSONResponse
    _RESP_CLASS = ORJSONResponse
except ImportError:
    _RESP_CLASS = None

log = logging.getLogger("embedding-server")

# ── Configuration (override via env vars) ─────────────────────────
MODEL_NAME    = os.getenv("MODEL_NAME", "hf-hub:Marqo/marqo-ecommerce-embeddings-B")
DEVICE        = os.getenv("DEVICE", "cuda")
HOST          = os.getenv("HOST", "0.0.0.0")
PORT          = int(os.getenv("PORT", "8090"))
MAX_BATCH     = int(os.getenv("MAX_BATCH", "64"))
BATCH_WAIT_MS = float(os.getenv("BATCH_WAIT_MS", "5"))
USE_COMPILE   = os.getenv("TORCH_COMPILE", "1") != "0"
MAX_QUEUE     = int(os.getenv("MAX_QUEUE", "2048"))
MAX_INPUT     = int(os.getenv("MAX_INPUT", "256"))
INFER_TIMEOUT = float(os.getenv("INFER_TIMEOUT", "30"))


# ── Metrics ───────────────────────────────────────────────────────
class Metrics:
    def __init__(self, window=60):
        self.start_time = time.time()
        self._lock = threading.Lock()
        # Counters
        self.total_requests = 0
        self.total_texts = 0
        self.total_errors = 0
        self.active_requests = 0
        self.total_batches = 0
        self.total_batch_texts = 0
        # Status code breakdown
        self.status_counts: dict[int, int] = {}
        # Rolling latency window (last N requests)
        self._latencies: deque[float] = deque(maxlen=5000)
        # Rolling RPS tracking (timestamps of recent requests)
        self._req_timestamps: deque[float] = deque(maxlen=10000)
        # GPU stats (updated by background thread)
        self.gpu = {}

    def record_request(self, latency_ms: float, status: int, n_texts: int):
        now = time.time()
        with self._lock:
            self.total_requests += 1
            self.total_texts += n_texts
            self._latencies.append(latency_ms)
            self._req_timestamps.append(now)
            self.status_counts[status] = self.status_counts.get(status, 0) + 1
            if status >= 400:
                self.total_errors += 1

    def record_batch(self, n_texts: int):
        with self._lock:
            self.total_batches += 1
            self.total_batch_texts += n_texts

    def inc_active(self):
        with self._lock:
            self.active_requests += 1

    def dec_active(self):
        with self._lock:
            self.active_requests -= 1

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            lats = list(self._latencies)
            # RPS over last 1s, 10s, 60s
            rps = {}
            for window, label in [(1, "1s"), (10, "10s"), (60, "60s")]:
                cutoff = now - window
                count = sum(1 for t in self._req_timestamps if t >= cutoff)
                rps[label] = round(count / window, 1)

            pcts = {}
            if lats:
                arr = np.array(lats)
                pcts = {
                    "avg": round(float(np.mean(arr)), 2),
                    "p50": round(float(np.percentile(arr, 50)), 2),
                    "p95": round(float(np.percentile(arr, 95)), 2),
                    "p99": round(float(np.percentile(arr, 99)), 2),
                    "min": round(float(np.min(arr)), 2),
                    "max": round(float(np.max(arr)), 2),
                }

            return {
                "uptime_s": round(now - self.start_time, 1),
                "total_requests": self.total_requests,
                "total_texts": self.total_texts,
                "total_errors": self.total_errors,
                "active_requests": self.active_requests,
                "queue_depth": G.queue.qsize() if G.queue else 0,
                "rps": rps,
                "latency_ms": pcts,
                "status_codes": dict(self.status_counts),
                "batches": {
                    "total": self.total_batches,
                    "total_texts": self.total_batch_texts,
                    "avg_size": round(self.total_batch_texts / self.total_batches, 1) if self.total_batches else 0,
                },
                "gpu": dict(self.gpu),
            }

M = Metrics()


def _gpu_monitor_loop():
    """Background thread: poll nvidia-smi every second."""
    while True:
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            vals = [float(x.strip()) for x in r.stdout.strip().split(",")]
            M.gpu = {
                "util_pct": vals[0], "mem_used_mb": vals[1], "mem_total_mb": vals[2],
                "temp_c": vals[3], "power_w": vals[4],
            }
        except Exception:
            pass
        time.sleep(1)


# ── Request / Response ────────────────────────────────────────────
DEFAULT_DIMS = int(os.getenv("DEFAULT_DIMS", "512"))


class EmbeddingRequest(BaseModel):
    model: str
    input: Union[str, list[str]]
    dimensions: int = DEFAULT_DIMS


# ── Singleton state ───────────────────────────────────────────────
class _G:
    model = None
    tokenizer = None
    device: torch.device = None
    embed_dim: int = 0
    queue: asyncio.Queue = None
    processor = None

G = _G()


# ── Dynamic batching engine ──────────────────────────────────────
class _Job:
    __slots__ = ("texts", "dims", "event", "result", "error")

    def __init__(self, texts: list[str], dims: int):
        self.texts = texts
        self.dims = dims
        self.event = asyncio.Event()
        self.result: np.ndarray | None = None
        self.error: str | None = None


async def _batch_loop():
    """Continuously drain the queue and run batched GPU inference."""
    batch_wait = BATCH_WAIT_MS / 1000.0

    while True:
        # ── Block until at least one job arrives ──
        jobs: list[_Job] = []
        try:
            jobs.append(await asyncio.wait_for(G.queue.get(), timeout=1.0))
        except asyncio.TimeoutError:
            continue

        # ── Greedily collect more jobs within the time window ──
        deadline = time.monotonic() + batch_wait
        n_texts = len(jobs[0].texts)
        while n_texts < MAX_BATCH:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                j = await asyncio.wait_for(G.queue.get(), timeout=remaining)
                jobs.append(j)
                n_texts += len(j.texts)
            except asyncio.TimeoutError:
                break

        # ── Flatten all texts and track boundaries ──
        all_texts: list[str] = []
        spans: list[tuple[int, int]] = []
        for j in jobs:
            lo = len(all_texts)
            all_texts.extend(j.texts)
            spans.append((lo, len(all_texts)))

        # ── Run GPU inference ──
        M.record_batch(len(all_texts))
        try:
            tokens = G.tokenizer(all_texts).to(G.device)
            with torch.inference_mode():
                emb = G.model.encode_text(tokens, normalize=True)
            emb_np = emb.float().cpu().numpy()

            for j, (lo, hi) in zip(jobs, spans):
                d = min(j.dims, emb_np.shape[1])
                chunk = emb_np[lo:hi, :d]
                if d < emb_np.shape[1]:
                    # Re-normalise after dimension truncation (Matryoshka)
                    norms = np.linalg.norm(chunk, axis=1, keepdims=True)
                    chunk = chunk / np.maximum(norms, 1e-12)
                j.result = chunk
                j.event.set()

        except Exception as exc:
            log.exception("Batch inference failed")
            for j in jobs:
                j.error = str(exc)
                j.event.set()


# ── Lifespan ──────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(_app: FastAPI):
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    log.info("Loading model: %s", MODEL_NAME)
    model, _, _ = open_clip.create_model_and_transforms(MODEL_NAME)
    model = model.eval().half().to(DEVICE)

    if USE_COMPILE:
        log.info("Compiling text encoder with torch.compile …")
        try:
            model.encode_text = torch.compile(model.encode_text)
        except Exception:
            log.warning("torch.compile failed — continuing without it", exc_info=True)

    G.model = model
    G.tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    G.device = torch.device(DEVICE)
    G.queue = asyncio.Queue(maxsize=MAX_QUEUE)

    # Probe embedding dimension
    with torch.inference_mode():
        dummy = G.tokenizer(["probe"]).to(G.device)
        G.embed_dim = model.encode_text(dummy, normalize=True).shape[-1]
    log.info("Embedding dimension: %d", G.embed_dim)

    # Warm up GPU + trigger torch.compile JIT
    log.info("Warming up (first run compiles CUDA kernels) …")
    with torch.inference_mode():
        warmup = G.tokenizer(["warmup"] * 8).to(G.device)
        for _ in range(10):
            model.encode_text(warmup, normalize=True)
    torch.cuda.synchronize()

    # Start GPU monitor thread
    threading.Thread(target=_gpu_monitor_loop, daemon=True).start()

    G.processor = asyncio.create_task(_batch_loop())
    M.start_time = time.time()
    log.info("Server ready — %s:%d", HOST, PORT)
    yield

    G.processor.cancel()
    try:
        await G.processor
    except asyncio.CancelledError:
        pass


# ── App ───────────────────────────────────────────────────────────
_kw = {"lifespan": lifespan, "title": "Embedding Server"}
if _RESP_CLASS:
    _kw["default_response_class"] = _RESP_CLASS
app = FastAPI(**_kw)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    if request.url.path in ("/health", "/metrics"):
        return await call_next(request)
    M.inc_active()
    t0 = time.perf_counter()
    try:
        response: Response = await call_next(request)
        latency = (time.perf_counter() - t0) * 1000
        M.record_request(latency, response.status_code, 0)
        return response
    except Exception:
        M.record_request((time.perf_counter() - t0) * 1000, 500, 0)
        raise
    finally:
        M.dec_active()


@app.get("/metrics")
async def metrics():
    return M.snapshot()


@app.get("/health")
async def health():
    if G.device is None:
        raise HTTPException(503, "Model not loaded")
    mem = torch.cuda.memory_allocated(G.device) / (1024 ** 2)
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": str(G.device),
        "embed_dim": DEFAULT_DIMS,
        "max_dim": G.embed_dim,
        "gpu_mem_mb": round(mem, 1),
    }


@app.post("/v1/embeddings")
async def create_embeddings(req: EmbeddingRequest):
    texts = [req.input] if isinstance(req.input, str) else req.input
    if not texts:
        raise HTTPException(400, "input must not be empty")
    if len(texts) > MAX_INPUT:
        raise HTTPException(400, f"max {MAX_INPUT} texts per request")

    dims = req.dimensions
    if dims < 1:
        raise HTTPException(400, "dimensions must be >= 1")
    if dims > G.embed_dim:
        raise HTTPException(
            400, f"dimensions ({dims}) exceeds model max ({G.embed_dim})"
        )

    job = _Job(texts, dims)
    try:
        G.queue.put_nowait(job)
    except asyncio.QueueFull:
        raise HTTPException(503, "Server overloaded — try again")

    try:
        await asyncio.wait_for(job.event.wait(), timeout=INFER_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(504, "Inference timeout")

    if job.error:
        raise HTTPException(500, job.error)

    # Update text count in metrics (middleware only sees the HTTP layer)
    with M._lock:
        M.total_texts += len(texts)

    data = [
        {"object": "embedding", "embedding": row.tolist(), "index": i}
        for i, row in enumerate(job.result)
    ]
    return {
        "object": "list",
        "data": data,
        "model": req.model,
        "usage": {"prompt_tokens": 0, "total_tokens": 0},
    }


# ── Entrypoint ────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    uvicorn.run(
        "server:app",
        host=HOST,
        port=PORT,
        workers=1,
        log_level="info",
        access_log=False,
    )
