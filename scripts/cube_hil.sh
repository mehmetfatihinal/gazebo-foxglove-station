#!/usr/bin/env bash
set -euo pipefail

# Mac üzerinde Gazebo -> USB Cube Orange HIL Motor Köprüsünü başlatır.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
HIL_PY="$WS_DIR/.hil_venv/bin/python"

if [ ! -x "$HIL_PY" ]; then
  echo "[HIL] .hil_venv bulunamadı; pymavlink + pyserial kuruluyor..."
  if command -v uv >/dev/null 2>&1; then
    uv venv "$WS_DIR/.hil_venv"
    uv pip install --python "$HIL_PY" pymavlink pyserial
  else
    python3 -m venv "$WS_DIR/.hil_venv"
    "$HIL_PY" -m pip install --upgrade pip pymavlink pyserial
  fi
fi

exec "$HIL_PY" "$SCRIPT_DIR/cube_hil_bridge.py" "$@"
