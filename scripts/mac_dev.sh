#!/usr/bin/env bash
set -euo pipefail

# Mac'te Colima + Docker üzerinden ROS 2 Humble geliştirme kabuğu başlatır.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if ! colima status >/dev/null 2>&1; then
  echo "[mergen] Colima başlatılıyor (4 CPU, 6 GB RAM)..."
  colima start --cpu 4 --memory 6
fi

cd "$WS_DIR/docker"
docker rm -f mergen_ros2_dev >/dev/null 2>&1 || true
docker compose run --rm --name mergen_ros2_dev --service-ports mergen_ros2 "$@"
