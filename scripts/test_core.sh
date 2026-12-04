#!/usr/bin/env bash
set -euo pipefail

# ROS 2 (rclpy) olmadan tüm saf Python çekirdek modüllerini test eder.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$HOME/dev/auv-telemetri/backend/.venv/bin/python" ]; then
    PYTHON_BIN="$HOME/dev/auv-telemetri/backend/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

export PYTHONPATH="$WS_DIR/src/mergen_hardware:$WS_DIR/src/mergen_control:$WS_DIR/src/mergen_sensors:$WS_DIR/src/mergen_perception:$WS_DIR/src/mergen_navigation:$WS_DIR/src/mergen_mission:$WS_DIR/src/mergen_sim:${PYTHONPATH:-}"

echo "[mergen] Çekirdek birim testleri çalıştırılıyor ($PYTHON_BIN)..."
for test_dir in "$WS_DIR"/src/*/test; do
  if [ -d "$test_dir" ]; then
    echo "=== $(basename "$(dirname "$test_dir")") ==="
    "$PYTHON_BIN" -m unittest discover -s "$test_dir" -p "test_*.py" -v
  fi
done
