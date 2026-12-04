#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$WS_DIR"

# ROS 2 setup.bash tanımsız değişken (AMENT_TRACE_SETUP_FILES) okuduğu için source sırasında -u kapatılır
set +u
source /opt/ros/humble/setup.bash
set -u
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
echo ""
echo "[mergen] Derleme tamamlandı. Ortamı yüklemek için:"
echo "  source install/setup.bash"
