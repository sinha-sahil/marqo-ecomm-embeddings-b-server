#!/usr/bin/env python3
"""Comprehensive end-to-end test suite for the embedding server.

Covers: functional correctness, output quality, semantic similarity,
edge cases, load/stress testing, and resource monitoring.
"""

import asyncio
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

import aiohttp
import numpy as np

BASE_URL = "http://localhost:8090"
EMBED_URL = f"{BASE_URL}/v1/embeddings"
HEALTH_URL = f"{BASE_URL}/health"


# ═══════════════════════════════════════════════════════════════════
#  Resource Monitor
# ═══════════════════════════════════════════════════════════════════
class ResourceMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self.running = False
        self.thread = None
        self.samples = []

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=5)

    def _loop(self):
        while self.running:
            s = self._sample()
            if s:
                self.samples.append(s)
            time.sleep(self.interval)

    def _sample(self):
        try:
            r = subprocess.run(
                ["nvidia-smi",
                 "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            gpu_util, gpu_mem, gpu_total, gpu_temp, gpu_power = [
                float(x.strip()) for x in r.stdout.strip().split(",")
            ]
            with open("/proc/stat") as f:
                parts = f.readline().split()
            cpu_vals = [int(x) for x in parts[1:]]
            cpu_total = sum(cpu_vals)
            cpu_idle = cpu_vals[3]

            with open("/proc/meminfo") as f:
                lines = f.readlines()
            mi = {}
            for ln in lines[:5]:
                k, v = ln.split()[0].rstrip(":"), int(ln.split()[1])
                mi[k] = v
            ram_total = mi.get("MemTotal", 0) / 1024
            ram_used = ram_total - mi.get("MemAvailable", 0) / 1024

            return dict(
                t=time.time(), gpu_util=gpu_util, gpu_mem=gpu_mem,
                gpu_total=gpu_total, gpu_temp=gpu_temp, gpu_power=gpu_power,
                cpu_total=cpu_total, cpu_idle=cpu_idle,
                ram_used=ram_used, ram_total=ram_total,
            )
        except Exception:
            return None

    def summary(self):
        if len(self.samples) < 2:
            return {}
        cpu_pcts = []
        for i in range(1, len(self.samples)):
            dt = self.samples[i]["cpu_total"] - self.samples[i - 1]["cpu_total"]
            di = self.samples[i]["cpu_idle"] - self.samples[i - 1]["cpu_idle"]
            if dt > 0:
                cpu_pcts.append((1 - di / dt) * 100)
        s = self.samples
        return dict(
            gpu_util_avg=statistics.mean([x["gpu_util"] for x in s]),
            gpu_util_max=max(x["gpu_util"] for x in s),
            gpu_mem_avg=statistics.mean([x["gpu_mem"] for x in s]),
            gpu_mem_max=max(x["gpu_mem"] for x in s),
            gpu_mem_total=s[0]["gpu_total"],
            gpu_temp_avg=statistics.mean([x["gpu_temp"] for x in s]),
            gpu_temp_max=max(x["gpu_temp"] for x in s),
            gpu_power_avg=statistics.mean([x["gpu_power"] for x in s]),
            gpu_power_max=max(x["gpu_power"] for x in s),
            cpu_avg=statistics.mean(cpu_pcts) if cpu_pcts else 0,
            cpu_max=max(cpu_pcts) if cpu_pcts else 0,
            ram_avg=statistics.mean([x["ram_used"] for x in s]),
            ram_max=max(x["ram_used"] for x in s),
            ram_total=s[0]["ram_total"],
            n_samples=len(s),
        )


# ═══════════════════════════════════════════════════════════════════
#  Data structures
# ═══════════════════════════════════════════════════════════════════
@dataclass
class TR:
    name: str
    passed: bool
    detail: str = ""
    latency_ms: float = 0.0


@dataclass
class LR:
    name: str
    total: int
    ok: int
    fail: int
    dur: float
    lats: list = field(default_factory=list)

    @property
    def rps(self): return self.ok / self.dur if self.dur else 0
    @property
    def avg(self): return statistics.mean(self.lats) if self.lats else 0
    @property
    def p50(self): return float(np.percentile(self.lats, 50)) if self.lats else 0
    @property
    def p95(self): return float(np.percentile(self.lats, 95)) if self.lats else 0
    @property
    def p99(self): return float(np.percentile(self.lats, 99)) if self.lats else 0
    @property
    def mn(self): return min(self.lats) if self.lats else 0
    @property
    def mx(self): return max(self.lats) if self.lats else 0


# ═══════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════
async def emb(session, inp, dims=512, model="test"):
    payload = {"model": model, "input": inp, "dimensions": dims}
    t0 = time.perf_counter()
    async with session.post(EMBED_URL, json=payload) as r:
        data = await r.json()
        return r.status, data, (time.perf_counter() - t0) * 1000


def cosim(a, b):
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# ═══════════════════════════════════════════════════════════════════
#  Phase 1: Functional Correctness
# ═══════════════════════════════════════════════════════════════════
async def phase_functional(session):
    R = []

    # Health
    async with session.get(HEALTH_URL) as r:
        d = await r.json()
    R.append(TR("health_endpoint", r.status == 200 and d.get("status") == "ok", str(d)))

    # Single string input
    st, d, lt = await emb(session, "test product")
    R.append(TR("single_string_input", st == 200 and len(d["data"]) == 1 and len(d["data"][0]["embedding"]) == 512,
                f"dim={len(d['data'][0]['embedding'])}", lt))

    # List input
    st, d, lt = await emb(session, ["hello", "world"])
    R.append(TR("list_input", st == 200 and len(d["data"]) == 2, f"n={len(d['data'])}", lt))

    # Dimensions
    for dim in [1, 32, 64, 128, 256, 384, 512, 768]:
        st, d, lt = await emb(session, "test", dims=dim)
        adim = len(d["data"][0]["embedding"]) if st == 200 else 0
        R.append(TR(f"dim_{dim}", st == 200 and adim == dim, f"got={adim}", lt))

    # Batch sizes
    for bs in [1, 2, 5, 10, 25, 50, 100, 200]:
        texts = [f"product {i}" for i in range(bs)]
        st, d, lt = await emb(session, texts)
        R.append(TR(f"batch_{bs}", st == 200 and len(d["data"]) == bs,
                     f"got={len(d.get('data', []))}", lt))

    # Response schema
    st, d, lt = await emb(session, "schema check")
    ok = (d.get("object") == "list" and "data" in d and "model" in d and "usage" in d
          and d["data"][0].get("object") == "embedding" and "index" in d["data"][0]
          and "embedding" in d["data"][0])
    R.append(TR("response_schema", ok, str(sorted(d.keys()))))

    # Index ordering
    st, d, lt = await emb(session, [f"t{i}" for i in range(10)])
    idx = [x["index"] for x in d["data"]]
    R.append(TR("index_ordering", idx == list(range(10)), str(idx)))

    # Model passthrough
    st, d, lt = await emb(session, "t", model="my-custom-model-name")
    R.append(TR("model_passthrough", d.get("model") == "my-custom-model-name", d.get("model", "")))

    # Error: empty list
    async with session.post(EMBED_URL, json={"model": "t", "input": [], "dimensions": 512}) as r:
        R.append(TR("err_empty_input", r.status == 400, f"status={r.status}"))

    # Error: dims too large
    st, d, lt = await emb(session, "t", dims=1024)
    R.append(TR("err_dims_too_large", st == 400, f"status={st}"))

    # Error: dims < 1
    st, d, lt = await emb(session, "t", dims=0)
    R.append(TR("err_dims_zero", st in (400, 422), f"status={st}"))

    # Error: missing fields
    async with session.post(EMBED_URL, json={"model": "t"}) as r:
        R.append(TR("err_missing_input", r.status == 422, f"status={r.status}"))

    return R


# ═══════════════════════════════════════════════════════════════════
#  Phase 2: Output Quality
# ═══════════════════════════════════════════════════════════════════
async def phase_quality(session):
    R = []

    # L2 norm check (full dim)
    _, d, _ = await emb(session, "normalization test vector", dims=768)
    v = np.array(d["data"][0]["embedding"])
    n = float(np.linalg.norm(v))
    R.append(TR("l2_norm_768", abs(n - 1.0) < 0.005, f"norm={n:.6f}"))

    # L2 norm check (truncated)
    for dim in [512, 256, 128]:
        _, d, _ = await emb(session, "normalization test vector", dims=dim)
        v = np.array(d["data"][0]["embedding"])
        n = float(np.linalg.norm(v))
        R.append(TR(f"l2_norm_{dim}", abs(n - 1.0) < 0.005, f"norm={n:.6f}"))

    # Determinism (10 runs)
    embs = []
    for _ in range(10):
        _, d, _ = await emb(session, "exact determinism check phrase")
        embs.append(d["data"][0]["embedding"])
    all_same = all(embs[0] == embs[i] for i in range(1, len(embs)))
    R.append(TR("determinism_10_runs", all_same, "10/10 identical" if all_same else "MISMATCH"))

    # Different inputs produce different outputs
    _, d1, _ = await emb(session, "red leather handbag")
    _, d2, _ = await emb(session, "quantum physics textbook")
    s = cosim(d1["data"][0]["embedding"], d2["data"][0]["embedding"])
    R.append(TR("different_inputs_differ", s < 0.85, f"sim={s:.4f}"))

    # Non-zero
    _, d, _ = await emb(session, "non zero embedding check")
    v = np.array(d["data"][0]["embedding"])
    R.append(TR("non_zero", bool(np.any(v != 0)), f"max_abs={np.max(np.abs(v)):.4f}"))

    # Value range [-1, 1]
    R.append(TR("value_range", bool(np.all(np.abs(v) <= 1.0)),
                f"[{float(np.min(v)):.4f}, {float(np.max(v)):.4f}]"))

    # Semantic similarity battery
    SEM_TESTS = [
        ("wireless headphones",       "bluetooth earbuds",      "nuclear reactor"),
        ("red dress",                  "scarlet gown",           "car engine oil"),
        ("laptop computer",            "notebook PC",            "fresh organic apples"),
        ("running shoes",              "athletic sneakers",      "diamond necklace"),
        ("coffee maker",               "espresso machine",       "winter ski jacket"),
        ("smartphone case",            "phone cover",            "fishing rod"),
        ("USB flash drive",            "thumb drive 64GB",       "yoga mat"),
        ("gaming mouse",               "ergonomic computer mouse","bath towel set"),
        ("electric guitar",            "acoustic guitar",        "washing machine"),
        ("protein powder",             "whey protein supplement","curtain rod"),
        ("baby stroller",              "infant pram",            "power drill"),
        ("leather wallet",             "card holder bifold",     "garden hose"),
        ("mechanical keyboard",        "RGB gaming keyboard",    "scented candle"),
        ("noise cancelling earbuds",   "ANC wireless earphones", "kitchen knife set"),
        ("hiking backpack",            "trail rucksack 40L",     "printer ink cartridge"),
    ]
    for a, b, c in SEM_TESTS:
        _, da, _ = await emb(session, a)
        _, db, _ = await emb(session, b)
        _, dc, _ = await emb(session, c)
        sab = cosim(da["data"][0]["embedding"], db["data"][0]["embedding"])
        sac = cosim(da["data"][0]["embedding"], dc["data"][0]["embedding"])
        R.append(TR(f"sem:{a[:25]}", sab > sac, f"sim(a,b)={sab:.4f} > sim(a,c)={sac:.4f}"))

    # Truncation consistency: first N of full == requesting N (after renorm)
    _, dfull, _ = await emb(session, "truncation consistency check", dims=768)
    _, dtrunc, _ = await emb(session, "truncation consistency check", dims=256)
    full_trunc = np.array(dfull["data"][0]["embedding"][:256])
    full_trunc = full_trunc / np.linalg.norm(full_trunc)
    trunc = np.array(dtrunc["data"][0]["embedding"])
    s = cosim(full_trunc, trunc)
    R.append(TR("truncation_consistency", s > 0.999, f"cosim={s:.6f}"))

    # Batch vs individual consistency
    texts = ["alpha product", "beta gadget", "gamma widget", "delta device", "epsilon tool"]
    _, dbatch, _ = await emb(session, texts)
    for i, t in enumerate(texts):
        _, di, _ = await emb(session, t)
        s = cosim(dbatch["data"][i]["embedding"], di["data"][0]["embedding"])
        R.append(TR(f"batch_v_single_{i}", s > 0.999, f"cosim={s:.6f}"))

    return R


# ═══════════════════════════════════════════════════════════════════
#  Phase 3: Edge Cases
# ═══════════════════════════════════════════════════════════════════
async def phase_edge(session):
    R = []
    cases = [
        ("single_char",        "a"),
        ("numbers",            "1234567890"),
        ("special_chars",      "!@#$%^&*()_+-=[]{}|;':\",./<>?"),
        ("unicode_cjk",        "日本語テスト 中文测试 한국어시험"),
        ("unicode_arabic",     "مرحبا بالعالم"),
        ("emoji",              "🎧 wireless 🎵 headphones 🔊"),
        ("long_text",          "premium quality product " * 200),
        ("whitespace",         "     "),
        ("newlines",           "line1\nline2\nline3\nline4"),
        ("tabs",               "col1\tcol2\tcol3"),
        ("mixed_lang",         "Hello こんにちは Bonjour مرحبا Привет"),
        ("html",               "<b>Bold</b> &amp; <script>alert(1)</script>"),
        ("json_str",           '{"name":"widget","price":29.99,"tags":["sale"]}'),
        ("url",                "https://example.com/product?id=123&color=red&size=XL"),
        ("repeated",           "x" * 500),
        ("single_word",        "headphones"),
        ("sentence",           "The quick brown fox jumps over the lazy dog."),
        ("paragraph",          "This is a product description. It has multiple sentences. "
                               "It describes features and benefits. Buy now for a great price. "
                               "Free shipping on orders over fifty dollars."),
        ("code_snippet",       "def hello(): return 'world' # python function"),
        ("sql_like",           "SELECT * FROM products WHERE price < 100 ORDER BY rating DESC"),
        ("path",               "/usr/local/bin/python3 --version"),
        ("csv_row",            "SKU001,Wireless Mouse,29.99,Electronics,In Stock"),
        ("empty_in_batch",     ["valid text", "", "another valid"]),
        ("single_in_list",     ["just one"]),
    ]
    for name, inp in cases:
        st, d, lt = await emb(session, inp)
        n = len(d["data"]) if st == 200 else 0
        expected = len(inp) if isinstance(inp, list) else 1
        R.append(TR(name, st == 200 and n == expected, f"n={n} lat={lt:.1f}ms", lt))

    return R


# ═══════════════════════════════════════════════════════════════════
#  Phase 4: Load & Stress Tests
# ═══════════════════════════════════════════════════════════════════
PRODUCT_TEXTS = [
    "wireless bluetooth headphones noise cancelling over ear",
    "organic cotton t-shirt men crew neck",
    "stainless steel water bottle insulated 32oz",
    "LED desk lamp adjustable brightness USB charging",
    "mechanical keyboard RGB backlit cherry MX switches",
    "yoga mat non-slip exercise fitness 6mm thick",
    "portable phone charger 10000mAh power bank",
    "cast iron skillet pre-seasoned 12 inch",
    "memory foam pillow cervical neck support",
    "running shoes men lightweight breathable mesh",
    "bamboo cutting board set kitchen accessories",
    "smart watch fitness tracker heart rate monitor",
    "noise cancelling earbuds true wireless Bluetooth 5.3",
    "ergonomic office chair lumbar support mesh back",
    "air purifier HEPA filter large room 500 sq ft",
    "electric toothbrush sonic rechargeable 5 modes",
    "laptop stand aluminum adjustable height foldable",
    "resistance bands set exercise workout gym home",
    "French press coffee maker stainless steel 34oz",
    "backpack waterproof travel laptop 15.6 inch",
    "wireless mouse ergonomic silent click USB receiver",
    "essential oil diffuser ultrasonic aromatherapy 300ml",
    "hiking boots men waterproof ankle support",
    "screen protector tempered glass iPhone 15 Pro",
    "instant pot pressure cooker 6 quart programmable",
    "blue light blocking glasses computer gaming",
    "USB-C hub multiport adapter HDMI ethernet SD card",
    "down comforter king size all season duvet insert",
    "electric kettle gooseneck temperature control 1L",
    "plant pot ceramic indoor drainage hole saucer set",
]


async def load_test(session, name, n, conc, dims=512, batch_size=1):
    sem = asyncio.Semaphore(conc)
    lats = []
    fails = 0
    lock = asyncio.Lock()

    async def one(i):
        nonlocal fails
        async with sem:
            if batch_size > 1:
                inp = [PRODUCT_TEXTS[(i + j) % len(PRODUCT_TEXTS)] for j in range(batch_size)]
            else:
                inp = PRODUCT_TEXTS[i % len(PRODUCT_TEXTS)]
            payload = {"model": "test", "input": inp, "dimensions": dims}
            t0 = time.perf_counter()
            try:
                async with session.post(EMBED_URL, json=payload) as r:
                    await r.read()
                    lat = (time.perf_counter() - t0) * 1000
                    if r.status == 200:
                        async with lock:
                            lats.append(lat)
                    else:
                        async with lock:
                            fails += 1
            except Exception:
                async with lock:
                    fails += 1

    t0 = time.perf_counter()
    await asyncio.gather(*[one(i) for i in range(n)])
    dur = time.perf_counter() - t0

    return LR(name=name, total=n, ok=len(lats), fail=fails, dur=dur, lats=lats)


async def phase_load(session):
    results = []

    # Warmup
    sys.stdout.write("  warmup …"); sys.stdout.flush()
    await load_test(session, "_warmup", 500, 50)
    print(" done")

    tests = [
        # (name,                    n_req, concurrency, dims, batch_size)
        ("sequential",              1000,    1,   512, 1),
        ("conc_10",                 5000,   10,   512, 1),
        ("conc_25",                 5000,   25,   512, 1),
        ("conc_50",                 5000,   50,   512, 1),
        ("conc_100",                5000,  100,   512, 1),
        ("conc_200",                5000,  200,   512, 1),
        ("burst_2000",              2000, 2000,   512, 1),
        ("batch10_conc50",          1000,   50,   512, 10),
        ("batch50_conc25",           500,   25,   512, 50),
        ("batch100_conc10",          300,   10,   512, 100),
        ("sustained_conc100",       5000,  100,   512, 1),
        ("dim768_conc50",           2000,   50,   768, 1),
        ("dim128_conc50",           2000,   50,   128, 1),
        ("dim32_conc50",            2000,   50,    32, 1),
    ]

    for name, n, conc, dims, bs in tests:
        sys.stdout.write(f"  {name} ({n} reqs, conc={conc}, bs={bs}) …"); sys.stdout.flush()
        r = await load_test(session, name, n, conc, dims=dims, batch_size=bs)
        print(f" {r.rps:.0f} req/s")
        results.append(r)

    return results


# ═══════════════════════════════════════════════════════════════════
#  Report
# ═══════════════════════════════════════════════════════════════════
def report(func, qual, edge, load, rsrc):
    W = 90
    print("\n" + "=" * W)
    print("  EMBEDDING SERVER — COMPREHENSIVE TEST REPORT".center(W))
    print("=" * W)

    def section(title, items):
        print(f"\n{'─' * W}")
        p = sum(1 for r in items if r.passed)
        print(f"  {title}   [{p}/{len(items)} passed]")
        print(f"{'─' * W}")
        for r in items:
            mark = "PASS" if r.passed else "FAIL"
            lat = f"  {r.latency_ms:.1f}ms" if r.latency_ms else ""
            print(f"  [{mark}] {r.name:<35} {r.detail}{lat}")

    section("FUNCTIONAL CORRECTNESS", func)
    section("OUTPUT QUALITY", qual)
    section("EDGE CASES", edge)

    # Load tests table
    print(f"\n{'─' * W}")
    total_req = sum(r.total for r in load)
    total_ok  = sum(r.ok for r in load)
    total_fail = sum(r.fail for r in load)
    print(f"  LOAD & STRESS TESTS   [total: {total_req:,} requests  ok: {total_ok:,}  fail: {total_fail:,}]")
    print(f"{'─' * W}")
    hdr = f"  {'Test':<25} {'Reqs':>6} {'OK':>6} {'Fail':>5} {'RPS':>8} {'Avg':>7} {'P50':>7} {'P95':>7} {'P99':>7} {'Max':>7}"
    print(hdr)
    print("  " + "·" * (len(hdr) - 2))
    for r in load:
        print(f"  {r.name:<25} {r.total:>6} {r.ok:>6} {r.fail:>5} "
              f"{r.rps:>7.0f}  {r.avg:>6.1f}  {r.p50:>6.1f}  {r.p95:>6.1f}  {r.p99:>6.1f}  {r.mx:>6.1f}")

    # Resource usage
    if rsrc:
        print(f"\n{'─' * W}")
        print(f"  RESOURCE USAGE (sampled every 0.5s, {rsrc['n_samples']} samples)")
        print(f"{'─' * W}")
        print(f"  GPU Utilization :  avg {rsrc['gpu_util_avg']:5.1f}%    max {rsrc['gpu_util_max']:5.1f}%")
        print(f"  GPU Memory      :  avg {rsrc['gpu_mem_avg']:5.0f} MB   max {rsrc['gpu_mem_max']:5.0f} MB   / {rsrc['gpu_mem_total']:.0f} MB")
        print(f"  GPU Temperature :  avg {rsrc['gpu_temp_avg']:5.1f} C    max {rsrc['gpu_temp_max']:5.1f} C")
        print(f"  GPU Power       :  avg {rsrc['gpu_power_avg']:5.1f} W    max {rsrc['gpu_power_max']:5.1f} W")
        print(f"  CPU Usage       :  avg {rsrc['cpu_avg']:5.1f}%    max {rsrc['cpu_max']:5.1f}%")
        print(f"  RAM Usage       :  avg {rsrc['ram_avg']:5.0f} MB   max {rsrc['ram_max']:5.0f} MB   / {rsrc['ram_total']:.0f} MB")

    # Summary
    all_tests = func + qual + edge
    tp = sum(1 for r in all_tests if r.passed)
    best = max(load, key=lambda r: r.rps)
    print(f"\n{'═' * W}")
    print(f"  SUMMARY")
    print(f"{'═' * W}")
    print(f"  Correctness tests :  {tp}/{len(all_tests)} passed  ({'ALL PASS' if tp == len(all_tests) else 'SOME FAILED'})")
    print(f"  Load test requests:  {total_req:,} total   {total_ok:,} succeeded   {total_fail:,} failed")
    print(f"  Success rate      :  {total_ok / total_req * 100:.2f}%")
    print(f"  Peak throughput   :  {best.rps:.0f} req/s  ({best.name})")
    seq = next((r for r in load if r.name == "sequential"), None)
    if seq:
        print(f"  Sequential latency:  avg {seq.avg:.1f}ms  p50 {seq.p50:.1f}ms  p99 {seq.p99:.1f}ms")
    print(f"{'═' * W}\n")


# ═══════════════════════════════════════════════════════════════════
#  Main
# ═══════════════════════════════════════════════════════════════════
async def main():
    print("=" * 60)
    print("  EMBEDDING SERVER — COMPREHENSIVE TEST SUITE")
    print("=" * 60)

    monitor = ResourceMonitor(interval=0.5)
    monitor.start()

    conn = aiohttp.TCPConnector(limit=500, force_close=False, enable_cleanup_closed=True)
    timeout = aiohttp.ClientTimeout(total=120)

    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as session:
        # Pre-flight
        print("\nPre-flight health check …")
        async with session.get(HEALTH_URL) as r:
            if r.status != 200:
                print("SERVER NOT RESPONDING — aborting"); return
            h = await r.json()
        print(f"  model={h['model']}  device={h['device']}  dim={h['embed_dim']}  gpu_mem={h['gpu_mem_mb']}MB")

        print("\n[Phase 1/4] Functional correctness …")
        func = await phase_functional(session)
        p = sum(1 for r in func if r.passed)
        print(f"  -> {p}/{len(func)} passed")

        print("\n[Phase 2/4] Output quality & semantic similarity …")
        qual = await phase_quality(session)
        p = sum(1 for r in qual if r.passed)
        print(f"  -> {p}/{len(qual)} passed")

        print("\n[Phase 3/4] Edge cases …")
        edge = await phase_edge(session)
        p = sum(1 for r in edge if r.passed)
        print(f"  -> {p}/{len(edge)} passed")

        print("\n[Phase 4/4] Load & stress tests …")
        load = await phase_load(session)

    monitor.stop()
    rsrc = monitor.summary()
    report(func, qual, edge, load, rsrc)


if __name__ == "__main__":
    asyncio.run(main())
