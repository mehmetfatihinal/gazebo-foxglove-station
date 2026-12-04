#!/usr/bin/env bash
set -euo pipefail

# Çalışan MERGENIYE ROS 2 konteynerine ikinci bir kabuk açar.
CID="$(docker ps -q --filter "ancestor=mergen-ros2:humble" | head -n 1)"
if [ -z "$CID" ]; then
  echo "[mergen] Çalışan mergen-ros2:humble konteyneri bulunamadı. Önce ./scripts/mac_dev.sh başlatın."
  exit 1
fi

exec docker exec -it "$CID" /entrypoint.sh bash
