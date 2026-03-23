#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/venv"
PID_FILE="$DIR/.server.pid"
LOG_FILE="$DIR/server.log"

export TORCH_COMPILE="${TORCH_COMPILE:-0}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

case "${1:-start}" in
  start)
    # Check for existing process
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "Server already running (PID $(cat "$PID_FILE"))"
      echo "  Logs:  tail -f $LOG_FILE"
      echo "  Stop:  $0 stop"
      exit 0
    fi

    echo "Starting embedding server …"
    cd "$DIR"
    nohup "$VENV/bin/python" server.py >> "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "PID $(cat "$PID_FILE") — waiting for ready …"

    # Wait up to 120s for health
    for i in $(seq 1 120); do
      if curl -sf http://localhost:8090/health > /dev/null 2>&1; then
        echo "Server ready ($(curl -s http://localhost:8090/health))"
        echo ""
        echo "  Health:     curl http://localhost:8090/health"
        echo "  Metrics:    curl http://localhost:8090/metrics"
        echo "  Dashboard:  $VENV/bin/python $DIR/dashboard.py"
        echo "  Logs:       tail -f $LOG_FILE"
        echo "  Stop:       $0 stop"

        # Launch dashboard if --dashboard flag was passed
        if [ "${2:-}" = "--dashboard" ]; then
          echo ""
          echo "Launching dashboard …"
          exec "$VENV/bin/python" "$DIR/dashboard.py"
        fi
        exit 0
      fi
      sleep 1
    done
    echo "Timed out waiting for server. Check $LOG_FILE"
    exit 1
    ;;

  dashboard)
    # Start server if not running, then launch dashboard
    if ! curl -sf http://localhost:8090/health > /dev/null 2>&1; then
      "$0" start
    fi
    exec "$VENV/bin/python" "$DIR/dashboard.py"
    ;;

  stop)
    if [ -f "$PID_FILE" ]; then
      PID=$(cat "$PID_FILE")
      if kill -0 "$PID" 2>/dev/null; then
        echo "Stopping server (PID $PID) …"
        kill "$PID"
        # Wait for graceful shutdown
        for i in $(seq 1 10); do
          kill -0 "$PID" 2>/dev/null || break
          sleep 1
        done
        if kill -0 "$PID" 2>/dev/null; then
          echo "Force killing …"
          kill -9 "$PID"
        fi
        echo "Stopped."
      else
        echo "PID $PID not running."
      fi
      rm -f "$PID_FILE"
    else
      echo "No PID file found. Checking for stray processes …"
      pkill -f "python.*server.py" 2>/dev/null && echo "Killed." || echo "Nothing running."
    fi
    ;;

  restart)
    "$0" stop
    sleep 1
    "$0" start
    ;;

  status)
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
      echo "Running (PID $(cat "$PID_FILE"))"
      curl -s http://localhost:8090/health 2>/dev/null | python3 -m json.tool || true
    else
      echo "Not running."
    fi
    ;;

  logs)
    tail -f "$LOG_FILE"
    ;;

  *)
    echo "Usage: $0 {start|start --dashboard|dashboard|stop|restart|status|logs}"
    exit 1
    ;;
esac
