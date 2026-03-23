#!/usr/bin/env python3
"""Benchmark the embedding server throughput."""

import asyncio
import json
import time
import urllib.request

import aiohttp


URL = "http://localhost:8090/v1/embeddings"
HEALTH_URL = "http://localhost:8090/health"
CONCURRENCY = 50
N_REQUESTS = 1000
PAYLOAD = {"model": "marqo-ecommerce-B", "input": "wireless bluetooth headphones noise cancelling", "dimensions": 512}


def check_health():
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=3) as r:
            info = json.loads(r.read())
            print(f"Server: {info.get('model')}  device={info.get('device')}  dim={info.get('embed_dim')}  gpu_mem={info.get('gpu_mem_mb')}MB")
    except Exception as e:
        print(f"Health check failed: {e}")
        raise SystemExit(1)


async def run_bench():
    sem = asyncio.Semaphore(CONCURRENCY)

    async def do_one(session: aiohttp.ClientSession):
        async with sem:
            async with session.post(URL, json=PAYLOAD) as resp:
                data = await resp.json()
                assert resp.status == 200, f"HTTP {resp.status}: {data}"
                return data

    async with aiohttp.ClientSession() as session:
        # Warmup
        print(f"Warming up ({CONCURRENCY} requests) …")
        await asyncio.gather(*[do_one(session) for _ in range(CONCURRENCY)])

        # Benchmark
        print(f"Running {N_REQUESTS} requests @ concurrency {CONCURRENCY} …")
        t0 = time.perf_counter()
        await asyncio.gather(*[do_one(session) for _ in range(N_REQUESTS)])
        elapsed = time.perf_counter() - t0

    rps = N_REQUESTS / elapsed
    avg_ms = elapsed / N_REQUESTS * 1000
    print(f"\n  {N_REQUESTS} requests in {elapsed:.2f}s")
    print(f"  Throughput: {rps:.0f} req/s")
    print(f"  Avg latency: {avg_ms:.1f}ms")


if __name__ == "__main__":
    check_health()
    asyncio.run(run_bench())
