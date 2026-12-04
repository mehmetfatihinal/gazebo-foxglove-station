#!/usr/bin/env bash
set -euo pipefail

# Havuz / deniz testlerinde kamera + sensör + algılama + görev akışını MCAP olarak kaydeder.
# Kaydedilen .mcap dosyaları doğrudan Foxglove Studio'da sürükle-bırak ile izlenebilir!
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_ROOT="${1:-$WS_DIR/bags}"
mkdir -p "$OUT_ROOT"
STAMP="$(date +%Y%m%d_%H%M%S)"
BAG_DIR="$OUT_ROOT/mergen_$STAMP"

echo "[mergen] MCAP kayıt başlatılıyor -> $BAG_DIR (durdurmak için Ctrl+C)"
exec ros2 bag record -s mcap -o "$BAG_DIR" \
  /auv/state \
  /auv/imu \
  /auv/depth \
  /auv/heading \
  /auv/gps \
  /auv/cmd_vel \
  /auv/control_source \
  /cmd_vel/autonomy \
  /cmd_vel/manual \
  /mission/status \
  /odom \
  /tf \
  /tf_static \
  /camera/image_raw/compressed \
  /front_camera/image_raw/compressed \
  /perception/lane \
  /perception/lane_debug/compressed \
  /perception/targets \
  /perception/target_debug/compressed \
  /perception/anomalies_summary \
  /perception/gorev2_json \
  /perception/gorev2_debug/compressed \
  /perception/prism_unfolding/compressed \
  /acoustic/pinger \
  /sonar/scan \
  /sonar/targets
