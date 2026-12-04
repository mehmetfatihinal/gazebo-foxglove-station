#!/usr/bin/env bash
set -euo pipefail

# Mac üzerinde USB Kamera + USB Cube Orange canlı şerit takibi ve motor testini başlatır.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HIL_PY="$WS_DIR/.hil_venv/bin/python"

if [ ! -x "$HIL_PY" ] || ! "$HIL_PY" -c "import cv2, pymavlink, serial" >/dev/null 2>&1; then
  echo "[USB] .hil_venv hazırlanıyor (numpy, opencv-python, pymavlink, pyserial)..."
  if command -v uv >/dev/null 2>&1; then
    [ -x "$HIL_PY" ] || uv venv "$WS_DIR/.hil_venv"
    uv pip install --python "$HIL_PY" numpy opencv-python pymavlink pyserial
  else
    [ -x "$HIL_PY" ] || python3 -m venv "$WS_DIR/.hil_venv"
    "$HIL_PY" -m pip install --upgrade pip numpy opencv-python pymavlink pyserial
  fi
fi

exec "$HIL_PY" "$SCRIPT_DIR/mac_usb_bench.py" "$@"
