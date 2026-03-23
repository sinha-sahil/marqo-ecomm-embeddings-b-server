#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="${INSTALL_DIR:-/opt/embedding-server}"
VENV_DIR="$INSTALL_DIR/venv"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()   { echo -e "  ${GREEN}[OK]${NC} $1"; }
warn() { echo -e "  ${YELLOW}[WARN]${NC} $1"; }
fail() { echo -e "  ${RED}[FAIL]${NC} $1"; exit 1; }

echo "============================================"
echo "  Marqo Ecommerce Embedding Server Installer"
echo "============================================"
echo "  Install dir: $INSTALL_DIR"
echo ""

# ── 1. System prerequisites ──────────────────────────────────────
echo "[1/8] Checking prerequisites …"

command -v python3 >/dev/null 2>&1 || fail "python3 not found. Install python3 first."
PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
ok "Python $PY_VER"

# Check python3-venv
if ! python3 -c "import ensurepip" 2>/dev/null; then
    echo ""
    warn "python3-venv not installed. Attempting to install …"
    if command -v apt >/dev/null 2>&1; then
        sudo apt install -y "python${PY_VER}-venv" || fail "Could not install python${PY_VER}-venv. Run: sudo apt install python${PY_VER}-venv"
    else
        fail "python3-venv not available. Install it for your distro."
    fi
fi
ok "python3-venv"

command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found. Install NVIDIA drivers first."
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
ok "GPU: $GPU_NAME"

# Detect CUDA version for PyTorch wheel selection
CUDA_RUNTIME=$(nvidia-smi | grep -oP 'CUDA Version: \K[0-9]+\.[0-9]+' || echo "")
if [ -z "$CUDA_RUNTIME" ]; then
    fail "Cannot detect CUDA version from nvidia-smi"
fi
CUDA_MAJOR=$(echo "$CUDA_RUNTIME" | cut -d. -f1)
CUDA_MINOR=$(echo "$CUDA_RUNTIME" | cut -d. -f2)

# Map to PyTorch CUDA wheel tag
if [ "$CUDA_MAJOR" -ge 13 ] || { [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 8 ]; }; then
    CUDA_TAG="cu128"
elif [ "$CUDA_MAJOR" -eq 12 ] && [ "$CUDA_MINOR" -ge 4 ]; then
    CUDA_TAG="cu124"
elif [ "$CUDA_MAJOR" -eq 12 ]; then
    CUDA_TAG="cu121"
elif [ "$CUDA_MAJOR" -eq 11 ]; then
    CUDA_TAG="cu118"
else
    fail "Unsupported CUDA version: $CUDA_RUNTIME"
fi
ok "CUDA $CUDA_RUNTIME → PyTorch wheel: $CUDA_TAG"

# ── 2. Create install directory ───────────────────────────────────
echo ""
echo "[2/8] Setting up install directory …"
sudo mkdir -p "$INSTALL_DIR"
sudo chown "$USER:$USER" "$INSTALL_DIR"
ok "$INSTALL_DIR"

# ── 3. Copy all project files ────────────────────────────────────
echo ""
echo "[3/8] Copying project files …"
for f in server.py dashboard.py start.sh bench.py test_suite.py requirements.txt; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
        cp "$SCRIPT_DIR/$f" "$INSTALL_DIR/"
    fi
done
chmod +x "$INSTALL_DIR/start.sh" "$INSTALL_DIR/dashboard.py" "$INSTALL_DIR/bench.py" 2>/dev/null || true
ok "Copied server, dashboard, start.sh, bench, test suite, requirements"

# ── 4. Create virtualenv ─────────────────────────────────────────
echo ""
echo "[4/8] Setting up Python virtualenv …"
if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR"
    ok "Created virtualenv"
else
    ok "Virtualenv already exists"
fi
source "$VENV_DIR/bin/activate"
pip install --upgrade pip --quiet
ok "pip upgraded"

# ── 5. Install PyTorch + dependencies ─────────────────────────────
echo ""
echo "[5/8] Installing PyTorch ($CUDA_TAG) …"
pip install torch --index-url "https://download.pytorch.org/whl/$CUDA_TAG" --quiet
ok "PyTorch installed"

echo ""
echo "[6/8] Installing remaining dependencies …"
pip install -r "$INSTALL_DIR/requirements.txt" --quiet
ok "All dependencies installed"

# ── 6. Verify CUDA works ─────────────────────────────────────────
echo ""
echo "[7/8] Verifying CUDA in PyTorch …"
CUDA_OK=$("$VENV_DIR/bin/python" -c "
import torch
if not torch.cuda.is_available():
    print('FAIL')
else:
    print(f'OK:{torch.cuda.get_device_name(0)}')
" 2>&1)

if [[ "$CUDA_OK" == OK:* ]]; then
    ok "CUDA working — ${CUDA_OK#OK:}"
else
    fail "PyTorch cannot see CUDA. Check drivers. Output: $CUDA_OK"
fi

# Pre-download model weights
echo "  Downloading model weights (cached in ~/.cache/huggingface) …"
"$VENV_DIR/bin/python" -c "
import open_clip
model, _, _ = open_clip.create_model_and_transforms('hf-hub:Marqo/marqo-ecommerce-embeddings-B')
print(f'  Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters')
"
ok "Model weights cached"

# ── 7. Install systemd service ────────────────────────────────────
echo ""
echo "[8/8] Installing systemd service …"

# Generate service file with correct user and paths
cat > /tmp/embedding-server.service <<UNIT
[Unit]
Description=Marqo Ecommerce Embedding Server
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$INSTALL_DIR
ExecStart=$VENV_DIR/bin/python $INSTALL_DIR/server.py
Restart=always
RestartSec=5

Environment="CUDA_VISIBLE_DEVICES=0"
Environment="TORCH_COMPILE=1"

ExecStartPre=/bin/bash -c 'nvidia-smi > /dev/null 2>&1'

LimitNOFILE=65536
LimitMEMLOCK=infinity
OOMScoreAdjust=200

[Install]
WantedBy=multi-user.target
UNIT

sudo cp /tmp/embedding-server.service /etc/systemd/system/
rm /tmp/embedding-server.service
sudo systemctl daemon-reload
sudo systemctl enable embedding-server
ok "systemd service installed and enabled"

# ── Done ──────────────────────────────────────────────────────────
echo ""
echo "============================================"
echo "  Installation complete!"
echo "============================================"
echo ""
echo "  Quick start:"
echo "    sudo systemctl start embedding-server"
echo "    curl http://localhost:8090/health"
echo ""
echo "  Or run manually:"
echo "    cd $INSTALL_DIR && ./start.sh start"
echo ""
echo "  Dashboard:"
echo "    cd $INSTALL_DIR && ./start.sh dashboard"
echo ""
echo "  Commands:"
echo "    ./start.sh start|stop|restart|status|logs|dashboard"
echo ""
echo "  Systemd:"
echo "    sudo systemctl {start|stop|restart|status} embedding-server"
echo "    journalctl -u embedding-server -f"
echo ""
