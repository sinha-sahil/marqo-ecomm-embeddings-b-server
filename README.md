# Marqo Ecommerce Embedding Server

High-performance text embedding server for [Marqo/marqo-ecommerce-embeddings-B](https://huggingface.co/Marqo/marqo-ecommerce-embeddings-B), exposing an OpenAI-compatible `/v1/embeddings` API with GPU-accelerated inference.

## Features

- **FP16 GPU inference** via PyTorch + CUDA
- **Dynamic request batching** — concurrent requests are grouped into GPU batches automatically
- **OpenAI-compatible API** — drop-in replacement for any client expecting `/v1/embeddings`
- **Matryoshka dimension support** — request any dimension from 1 to 768
- **Live monitoring dashboard** — terminal TUI with RPS, latency, GPU stats
- **Built-in metrics endpoint** — JSON metrics at `/metrics` for external monitoring
- **Production-ready** — systemd service, graceful shutdown, backpressure, timeouts

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 4080 Super, 16GB VRAM)
- NVIDIA drivers with CUDA 11.8+
- ~1.5GB VRAM at runtime

## Quick Start

```bash
# Clone / copy the project
cd embedding-server

# Install everything (venv, PyTorch, model weights, systemd)
./install.sh

# Start the server
./start.sh start

# Verify
curl http://localhost:8090/health
```

## Usage

### Start / Stop

```bash
./start.sh start              # start server (waits for health check)
./start.sh stop               # graceful shutdown
./start.sh restart            # stop + start
./start.sh status             # check if running
./start.sh logs               # tail server logs
./start.sh dashboard          # start server + open live dashboard
./start.sh start --dashboard  # same as above
```

### API

**POST /v1/embeddings**

```bash
# Single text
curl http://localhost:8090/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "marqo-ecommerce-B", "input": "wireless bluetooth headphones", "dimensions": 512}'

# Batch
curl http://localhost:8090/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "marqo-ecommerce-B", "input": ["headphones", "laptop stand", "usb cable"], "dimensions": 512}'
```

**Request**

| Field | Type | Default | Description |
|---|---|---|---|
| `model` | string | required | Model name (passed through to response) |
| `input` | string \| string[] | required | Text(s) to embed |
| `dimensions` | int | 512 | Output dimensions (1–768) |

**Response**

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "embedding": [0.012, -0.034, ...], "index": 0}
  ],
  "model": "marqo-ecommerce-B",
  "usage": {"prompt_tokens": 0, "total_tokens": 0}
}
```

**GET /health**

```json
{"status": "ok", "model": "...", "device": "cuda", "embed_dim": 512, "max_dim": 768, "gpu_mem_mb": 411.5}
```

**GET /metrics**

Returns live metrics: RPS (1s/10s/60s), latency percentiles, active requests, queue depth, batch stats, GPU utilization/VRAM/temperature/power, status code breakdown, uptime.

## Configuration

All settings are configurable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8090` | Server port |
| `HOST` | `0.0.0.0` | Bind address |
| `DEVICE` | `cuda` | PyTorch device |
| `DEFAULT_DIMS` | `512` | Default output dimensions |
| `MAX_BATCH` | `64` | Max texts per GPU batch |
| `BATCH_WAIT_MS` | `5` | Max wait to form a batch (ms) |
| `MAX_QUEUE` | `2048` | Request queue size (503 when full) |
| `MAX_INPUT` | `256` | Max texts per request |
| `INFER_TIMEOUT` | `30` | Inference timeout in seconds |
| `TORCH_COMPILE` | `1` | Enable torch.compile (`0` to disable) |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU selection |

## Performance

Benchmarked on NVIDIA RTX 4080 Super (16GB VRAM), 32GB RAM:

| Scenario | Throughput | Avg Latency |
|---|---|---|
| Sequential | 130 req/s | 7.7ms |
| 10 concurrent | 938 req/s | 10.5ms |
| 50 concurrent | 1,766 req/s | 27.6ms |
| 100 concurrent | 1,811 req/s | 54.2ms |
| Smaller dims (32d) | 2,518 req/s | 18.9ms |

Run the benchmark yourself:

```bash
pip install aiohttp
./venv/bin/python bench.py
```

Run the full test suite (40k+ requests, correctness + quality + load):

```bash
./venv/bin/python test_suite.py
```

## Systemd

The installer sets up a systemd service automatically. Manual control:

```bash
sudo systemctl start embedding-server
sudo systemctl stop embedding-server
sudo systemctl status embedding-server
journalctl -u embedding-server -f
```

## Project Structure

```
├── server.py                 Main server (FastAPI, batching, metrics)
├── dashboard.py              Live terminal monitoring dashboard
├── start.sh                  Process manager
├── install.sh                Full installer (prereqs, CUDA, venv, systemd)
├── bench.py                  Throughput benchmark
├── test_suite.py             Comprehensive test suite
├── requirements.txt          Python dependencies
├── embedding-server.service  systemd unit template
└── .gitignore
```
