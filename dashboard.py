#!/usr/bin/env python3
"""Live monitoring dashboard for the embedding server.

Usage:
    python dashboard.py              # default: http://localhost:8090
    python dashboard.py HOST:PORT    # custom endpoint
"""

import json
import sys
import time
import urllib.request
from datetime import timedelta

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

BASE = sys.argv[1] if len(sys.argv) > 1 else "localhost:8090"
METRICS_URL = f"http://{BASE}/metrics"
HEALTH_URL = f"http://{BASE}/health"
REFRESH_HZ = 2


def fetch(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def fmt_uptime(s):
    return str(timedelta(seconds=int(s)))


def make_header(m):
    up = fmt_uptime(m.get("uptime_s", 0))
    t = Text()
    t.append("  EMBEDDING SERVER MONITOR", style="bold white")
    t.append(f"    uptime {up}", style="dim")
    t.append(f"    [{BASE}]", style="dim cyan")
    return Panel(t, style="blue", height=3)


def make_throughput(m):
    tbl = Table(show_header=True, expand=True, padding=(0, 1))
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")

    rps = m.get("rps", {})
    tbl.add_row("RPS (1s)", f"[bold green]{rps.get('1s', 0)}[/]")
    tbl.add_row("RPS (10s)", f"{rps.get('10s', 0)}")
    tbl.add_row("RPS (60s)", f"{rps.get('60s', 0)}")
    tbl.add_row("", "")
    tbl.add_row("Total requests", f"{m.get('total_requests', 0):,}")
    tbl.add_row("Total texts", f"{m.get('total_texts', 0):,}")
    tbl.add_row("Total errors", f"[{'red' if m.get('total_errors', 0) else 'green'}]{m.get('total_errors', 0):,}[/]")
    tbl.add_row("", "")
    tbl.add_row("Active requests", f"[yellow]{m.get('active_requests', 0)}[/]")
    tbl.add_row("Queue depth", f"{m.get('queue_depth', 0)}")

    return Panel(tbl, title="Throughput", border_style="green")


def make_latency(m):
    tbl = Table(show_header=True, expand=True, padding=(0, 1))
    tbl.add_column("Percentile", style="bold")
    tbl.add_column("ms", justify="right")

    lat = m.get("latency_ms", {})
    if not lat:
        tbl.add_row("", "[dim]no data yet[/]")
        return Panel(tbl, title="Latency", border_style="yellow")

    tbl.add_row("avg", f"{lat.get('avg', 0):.1f}")
    tbl.add_row("p50", f"{lat.get('p50', 0):.1f}")
    tbl.add_row("p95", f"[yellow]{lat.get('p95', 0):.1f}[/]")
    tbl.add_row("p99", f"[red]{lat.get('p99', 0):.1f}[/]")
    tbl.add_row("min", f"{lat.get('min', 0):.1f}")
    tbl.add_row("max", f"{lat.get('max', 0):.1f}")

    return Panel(tbl, title="Latency", border_style="yellow")


def make_gpu(m):
    tbl = Table(show_header=True, expand=True, padding=(0, 1))
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")

    gpu = m.get("gpu", {})
    if not gpu:
        tbl.add_row("", "[dim]waiting for data[/]")
        return Panel(tbl, title="GPU", border_style="magenta")

    util = gpu.get("util_pct", 0)
    util_color = "green" if util < 50 else "yellow" if util < 80 else "red"
    tbl.add_row("Utilization", f"[{util_color}]{util:.0f}%[/]")

    mem_used = gpu.get("mem_used_mb", 0)
    mem_total = gpu.get("mem_total_mb", 1)
    mem_pct = mem_used / mem_total * 100
    mem_color = "green" if mem_pct < 50 else "yellow" if mem_pct < 80 else "red"
    tbl.add_row("VRAM", f"[{mem_color}]{mem_used:.0f}[/] / {mem_total:.0f} MB")
    tbl.add_row("VRAM %", f"[{mem_color}]{mem_pct:.1f}%[/]")

    temp = gpu.get("temp_c", 0)
    temp_color = "green" if temp < 60 else "yellow" if temp < 80 else "red"
    tbl.add_row("Temperature", f"[{temp_color}]{temp:.0f} C[/]")

    power = gpu.get("power_w", 0)
    tbl.add_row("Power", f"{power:.0f} W")

    return Panel(tbl, title="GPU", border_style="magenta")


def make_batching(m):
    tbl = Table(show_header=True, expand=True, padding=(0, 1))
    tbl.add_column("Metric", style="bold")
    tbl.add_column("Value", justify="right")

    b = m.get("batches", {})
    tbl.add_row("Total batches", f"{b.get('total', 0):,}")
    tbl.add_row("Total texts batched", f"{b.get('total_texts', 0):,}")
    tbl.add_row("Avg batch size", f"{b.get('avg_size', 0):.1f}")

    return Panel(tbl, title="Batching", border_style="cyan")


def make_status_codes(m):
    tbl = Table(show_header=True, expand=True, padding=(0, 1))
    tbl.add_column("Code", style="bold")
    tbl.add_column("Count", justify="right")

    codes = m.get("status_codes", {})
    if not codes:
        tbl.add_row("", "[dim]no requests yet[/]")
        return Panel(tbl, title="Status Codes", border_style="blue")

    for code in sorted(codes.keys(), key=lambda x: int(x)):
        c = int(code)
        color = "green" if c < 300 else "yellow" if c < 400 else "red"
        tbl.add_row(str(c), f"[{color}]{codes[code]:,}[/]")

    return Panel(tbl, title="HTTP Status", border_style="blue")


def build_layout(m):
    layout = Layout()

    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="bars", size=5),
    )

    layout["body"].split_row(
        Layout(name="left"),
        Layout(name="mid"),
        Layout(name="right"),
    )

    layout["left"].split_column(
        Layout(name="throughput"),
        Layout(name="status"),
    )
    layout["mid"].split_column(
        Layout(name="latency"),
        Layout(name="batching"),
    )
    layout["right"].split_column(
        Layout(name="gpu"),
    )

    layout["header"].update(make_header(m))
    layout["throughput"].update(make_throughput(m))
    layout["status"].update(make_status_codes(m))
    layout["latency"].update(make_latency(m))
    layout["batching"].update(make_batching(m))
    layout["gpu"].update(make_gpu(m))

    # GPU + activity bars
    gpu = m.get("gpu", {})
    rps = m.get("rps", {})
    gpu_util = gpu.get("util_pct", 0)
    gpu_mem_pct = gpu.get("mem_used_mb", 0) / max(gpu.get("mem_total_mb", 1), 1) * 100
    rps_1s = rps.get("1s", 0)

    bar_text = Text()
    bar_text.append("  GPU Util  ")
    util_color = "green" if gpu_util < 50 else "yellow" if gpu_util < 80 else "red"
    filled = int(gpu_util / 100 * 40)
    bar_text.append("█" * filled, style=util_color)
    bar_text.append("░" * (40 - filled), style="dim")
    bar_text.append(f" {gpu_util:.0f}%\n")

    bar_text.append("  VRAM      ")
    mem_color = "green" if gpu_mem_pct < 50 else "yellow" if gpu_mem_pct < 80 else "red"
    filled = int(gpu_mem_pct / 100 * 40)
    bar_text.append("█" * filled, style=mem_color)
    bar_text.append("░" * (40 - filled), style="dim")
    bar_text.append(f" {gpu_mem_pct:.1f}%\n")

    bar_text.append("  RPS       ")
    rps_pct = min(rps_1s / 3000 * 100, 100)  # scale to 3000 rps max
    rps_color = "green" if rps_1s < 1000 else "yellow" if rps_1s < 2000 else "red"
    filled = int(rps_pct / 100 * 40)
    bar_text.append("█" * filled, style=rps_color)
    bar_text.append("░" * (40 - filled), style="dim")
    bar_text.append(f" {rps_1s:.0f}/s")

    layout["bars"].update(Panel(bar_text, title="Live Gauges", border_style="white"))

    return layout


def main():
    console = Console()

    # Initial connectivity check
    health = fetch(HEALTH_URL)
    if not health:
        console.print(f"[red bold]Cannot reach server at {BASE}[/]")
        sys.exit(1)
    console.print(f"[green]Connected to {BASE}[/] — model: {health.get('model')}")

    empty_metrics = {
        "uptime_s": 0, "total_requests": 0, "total_texts": 0,
        "total_errors": 0, "active_requests": 0, "queue_depth": 0,
        "rps": {}, "latency_ms": {}, "status_codes": {},
        "batches": {}, "gpu": {},
    }

    with Live(build_layout(empty_metrics), console=console,
              refresh_per_second=REFRESH_HZ, screen=True) as live:
        while True:
            m = fetch(METRICS_URL) or empty_metrics
            live.update(build_layout(m))
            time.sleep(1 / REFRESH_HZ)


if __name__ == "__main__":
    main()
