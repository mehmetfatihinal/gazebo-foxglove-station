# Gazebo + Foxglove Station — MERGENIYE AUV/ROV 3B Simülasyon İstasyonu

MERGENIYE 8 motorlu insansız su altı aracı için **ROS 2 Humble**, **Ignition Gazebo Fortress** ve **Foxglove Studio** tabanlı 3B su altı simülasyon çalışma alanı.

Gazebo (`ign gazebo -s -r`) Docker içinde ekransız (headless) çalışarak fizik, hidrodinamik ve sanal kamera/IMU akışlarını üretir; `mergen_sim` içindeki `gz_vehicle_adapter_node` ise 3B sahne işaretçilerini (`/sim/world_markers`), deniz optiği uygulanmış sıkıştırılmış kamera görüntülerini (`/compressed`), odometri ve TF2 dönüşümlerini `foxglove_bridge` üzerinden Foxglove Studio'ya aktarır.

---

## Depo Yapısı

| Yol | Açıklama |
|---|---|
| `src/mergen_sim/` | **Ana Gazebo + Foxglove simülasyon paketi**: launch dosyaları, `gz_vehicle_adapter_node.py`, `flight_controller.py`, `sea_environment.py`, parkur geometrileri (`pool_layout.py`, `gorev1_layout.py`, `gorev2_layout.py`), SDF dünyaları (`worlds/`), anomali STL ağları (`meshes/anomalies/`), `config/gz_bridge.yaml` ve Foxglove layout JSON'ları |
| `src/mergen_bringup/` | 3B ROV modeli (`urdf/buyuk_rov.urdf`, `meshes/buyuk_rov.glb`), parametreler (`config/buyuk_rov.yaml`), genel Foxglove layout'u ve Gazebo'suz hafif simülasyon (`launch/sim.launch.py`) |
| `src/mergen_interfaces/` | Özel ROS 2 mesaj ve servis tanımları (`VehicleState`, `LaneState`, `TargetArray`, `SonarTarget`, `SetDepth`, `SetMission`, `TurnRelative`) |
| `src/mergen_hardware/` | Donanım soyutlama katmanı, 8 motorlu `FakeRovDriver` ve `ArduSubMavlinkDriver` |
| `src/mergen_control/` | Güvenlik hakemi (`E-STOP > Manuel > Otonom`), teleop ve PID kontrol |
| `src/mergen_sensors/` | Sanal/gerçek kamera, Ping360 360° sonar ve 45 kHz pinger düğümleri |
| `src/mergen_perception/` | Şerit algılama (`red_black`, `dark_lane`), YOLOv8 anomali tespiti ve Görev 2 kapı/halka/prizma algılama |
| `src/mergen_navigation/` | Dead reckoning + TF2 navigasyon düğümü |
| `src/mergen_mission/` | Otonom görev makineleri (`red_black_track`, `lane_patrol`, `yildizlar_g1`, `yildizlar_g2`, `yildizlar_g2_2`) ve Görev 1 Hakem Web UI (`:8090`) |
| `models/yolov8n_trained.pt` | Havuz anomali şekilleri (yıldız, yonca, kare, üçgen, daire, altıgen) için eğitilmiş YOLOv8 ağırlığı |
| `docker/` | ROS 2 Humble + Gazebo Fortress + `foxglove_bridge` Docker imajı ve `docker-compose.yml` (`8766:8765`, `8090:8090`) |
| `scripts/` | `mac_dev.sh`, `mac_shell.sh`, `build.sh`, `test_core.sh`, `record_bag.sh`, `cube_hil.sh` / `cube_hil_bridge.py` |

---

## Hızlı Başlangıç

### 1. Saf Python Çekirdek Testleri (Docker gerektirmez)

```bash
./scripts/test_core.sh
```

### 2. Docker Ortamını Derle ve Başlat (macOS / Linux)

```bash
cd docker && docker compose build && cd ..
./scripts/mac_dev.sh
```

Konteyner kabuğu açıldığında çalışma alanını derleyin:

```bash
./scripts/build.sh
source install/setup.bash
```

### 3. Gazebo Simülasyonlarını Başlatma

#### A) 5 Köşeli Kırmızı-Siyah Havuz Parkuru + YOLOv8 Anomali Algılama
```bash
ros2 launch mergen_sim gazebo_pool.launch.py
# Farklı deniz şartları için: sea_level:=calm | realistic | harsh
# YOLO kapalı (daha hafif CPU): enable_yolo:=false
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gazebo_layout.json`

#### B) TEKNOFEST Yıldızlar — Görev 1 (3 Karesel Waypoint + Ping360 + Hakem UI)
```bash
ros2 launch mergen_sim yildizlar_gorev1.launch.py
```
- **Hakem Web Arayüzü:** `http://127.0.0.1:8090`
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev1_layout.json`

#### C) TEKNOFEST Yıldızlar — Görev 2.1 (45 kHz Pingerli Kapı + A/B/C Üçgen Prizma)
```bash
ros2 launch mergen_sim yildizlar_gorev2.launch.py
# Özel renk/harf sırası: prism_config:="kirmizi:C,yesil:A,mavi:B"
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev2_layout.json`

#### D) TEKNOFEST Yıldızlar — Görev 2.2 (Pingerli Kapı + Yeşil Dairesel Halka)
```bash
ros2 launch mergen_sim yildizlar_gorev2_2.launch.py
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev2_layout.json`

#### E) Gazebo'suz Hafif Simülasyon (`FakeRovDriver`)
```bash
ros2 launch mergen_bringup sim.launch.py camera_source:=fake
```
- **Foxglove Layout:** `src/mergen_bringup/config/foxglove_layout.json`

---

## Foxglove Studio Bağlantısı

1. **Foxglove Studio** (masaüstü veya `app.foxglove.dev`) açın.
2. **Open Connection → Foxglove WebSocket** → `ws://127.0.0.1:8766` (Docker içinde `8765`, host'a `8766` olarak yönlendirilir).
3. **Layouts → Import from file** ile ilgili görev JSON dosyasını içe aktarın.

İkinci bir konteyner kabuğu açıp servis çağırmak için:
```bash
./scripts/mac_shell.sh
ros2 service call /auv/set_armed std_srvs/srv/SetBool "{data: true}"
ros2 service call /auv/estop std_srvs/srv/Trigger "{}"
```

### İsteğe Bağlı: MCAP Kaydı ve Cube Orange HIL Köprüsü
- Foxglove'da tekrar oynatılabilir `.mcap` kaydı almak için (konteyner içinde): `./scripts/record_bag.sh`
- Gazebo simülasyon komutlarını USB bağlı Cube Orange (ArduSub) kartına aktarmak için (Mac üzerinde): `./scripts/cube_hil.sh`
