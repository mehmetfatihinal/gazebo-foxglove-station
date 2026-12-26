# Gazebo + Foxglove Station — MERGENIYE AUV/ROV 3D Simulation Station

A 3D underwater simulation workspace for the 8-thruster MERGENIYE autonomous/remotely operated underwater vehicle, built with **ROS 2 Humble**, **Ignition Gazebo Fortress**, and **Foxglove Studio**.

Gazebo (`ign gazebo -s -r`) runs headless inside Docker to compute physics, hydrodynamics, and virtual camera/IMU streams. Inside `mergen_sim`, `gz_vehicle_adapter_node` publishes 3D scene markers (`/sim/world_markers`), underwater-optics compressed camera frames (`/compressed`), odometry, and TF2 transforms to Foxglove Studio via `foxglove_bridge`.

---

## Repository Structure

| Path | Description |
|---|---|
| `src/mergen_sim/` | **Core Gazebo + Foxglove simulation package**: launch files, `gz_vehicle_adapter_node.py`, `flight_controller.py`, `sea_environment.py`, course geometries (`pool_layout.py`, `gorev1_layout.py`, `gorev2_layout.py`), SDF worlds (`worlds/`), anomaly STL meshes (`meshes/anomalies/`), `config/gz_bridge.yaml`, and Foxglove layout JSON files |
| `src/mergen_bringup/` | 3D ROV model (`urdf/buyuk_rov.urdf`, `meshes/buyuk_rov.glb`), parameters (`config/buyuk_rov.yaml`), default Foxglove layout, and lightweight non-Gazebo simulation (`launch/sim.launch.py`) |
| `src/mergen_interfaces/` | Custom ROS 2 messages and services (`VehicleState`, `LaneState`, `TargetArray`, `SonarTarget`, `SetDepth`, `SetMission`, `TurnRelative`) |
| `src/mergen_hardware/` | Hardware abstraction layer, 8-thruster `FakeRovDriver`, and `ArduSubMavlinkDriver` |
| `src/mergen_control/` | Safety arbiter (`E-STOP > Manual > Autonomous`), teleop, and PID controller |
| `src/mergen_sensors/` | Virtual/real camera, Ping360 360° sonar, and 45 kHz pinger nodes |
| `src/mergen_perception/` | Lane detection (`red_black`, `dark_lane`), YOLOv8 anomaly detection, and Mission 2 gate/ring/prism perception |
| `src/mergen_navigation/` | Dead reckoning + TF2 navigation node |
| `src/mergen_mission/` | Autonomous mission state machines (`red_black_track`, `lane_patrol`, `yildizlar_g1`, `yildizlar_g2`, `yildizlar_g2_2`) and Mission 1 Judge Web UI (`:8090`) |
| `models/yolov8n_trained.pt` | Trained YOLOv8 weights for pool anomaly shapes (star, clover, square, triangle, circle, hexagon) |
| `docker/` | ROS 2 Humble + Gazebo Fortress + `foxglove_bridge` Docker image and `docker-compose.yml` (`8766:8765`, `8090:8090`) |
| `scripts/` | `mac_dev.sh`, `mac_shell.sh`, `build.sh`, `test_core.sh`, `record_bag.sh`, `cube_hil.sh` / `cube_hil_bridge.py` |

---

## Quick Start

### 1. Pure Python Core Tests (No Docker Required)

```bash
./scripts/test_core.sh
```

### 2. Build and Start the Docker Environment (macOS / Linux)

```bash
cd docker && docker compose build && cd ..
./scripts/mac_dev.sh
```

Once inside the container shell, build the workspace:

```bash
./scripts/build.sh
source install/setup.bash
```

### 3. Launch Gazebo Simulations

#### A) 5-Corner Red-Black Pool Track + YOLOv8 Anomaly Detection
```bash
ros2 launch mergen_sim gazebo_pool.launch.py
# Water visibility/conditions: sea_level:=calm | realistic | harsh
# Disable YOLO for lighter CPU load: enable_yolo:=false
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gazebo_layout.json`

#### B) TEKNOFEST Stars Category — Mission 1 (3 Square Waypoints + Ping360 + Judge UI)
```bash
ros2 launch mergen_sim yildizlar_gorev1.launch.py
```
- **Judge Web UI:** `http://127.0.0.1:8090`
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev1_layout.json`

#### C) TEKNOFEST Stars Category — Mission 2.1 (45 kHz Pinger Gate + A/B/C Triangular Prism)
```bash
ros2 launch mergen_sim yildizlar_gorev2.launch.py
# Custom color/letter mapping: prism_config:="kirmizi:C,yesil:A,mavi:B"
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev2_layout.json`

#### D) TEKNOFEST Stars Category — Mission 2.2 (Pinger Gate + Green Circular Ring)
```bash
ros2 launch mergen_sim yildizlar_gorev2_2.launch.py
```
- **Foxglove Layout:** `src/mergen_sim/config/foxglove_gorev2_layout.json`

#### E) Lightweight Simulation Without Gazebo (`FakeRovDriver`)
```bash
ros2 launch mergen_bringup sim.launch.py camera_source:=fake
```
- **Foxglove Layout:** `src/mergen_bringup/config/foxglove_layout.json`

---

## Connecting Foxglove Studio

1. Open **Foxglove Studio** (desktop app or `app.foxglove.dev`).
2. Go to **Open Connection → Foxglove WebSocket** → `ws://127.0.0.1:8766` (runs on port `8765` inside Docker, forwarded to `8766` on the host).
3. Use **Layouts → Import from file** to load the corresponding mission layout JSON.

To open a second container shell and invoke ROS 2 services:
```bash
./scripts/mac_shell.sh
ros2 service call /auv/set_armed std_srvs/srv/SetBool "{data: true}"
ros2 service call /auv/estop std_srvs/srv/Trigger "{}"
```

### Optional: MCAP Recording & Cube Orange HIL Bridge
- Record replayable `.mcap` bags for Foxglove (inside the container): `./scripts/record_bag.sh`
- Bridge Gazebo simulation commands to a USB-connected Cube Orange (ArduSub) flight controller (on macOS): `./scripts/cube_hil.sh`
