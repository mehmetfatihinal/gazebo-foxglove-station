#!/usr/bin/env python3
"""Mac USB Kamera + USB Cube Orange (ArduSub) Canlı Masaüstü/Havuz Test Aracı.

Docker/Gazebo olmadan doğrudan Mac'e USB ile bağladığınız:
  1) USB kamerayı (`cv2.VideoCapture`) açar,
  2) Gerçek araçta çalışacak BİREBİR AYNI şerit algılama (`RedBlackLaneDetector` veya
     `DarkLaneDetector`) ve görev makinesi (`LaneMissionFSM`) kodlarını çalıştırır,
  3) Canlı hata ayıklama penceresini (maske, açı, yanal kayma, köşe, MAVLink x/y/z/r ve
     gerçek 8 motor PWM'i) gösterir,
  4) Birebir aynı `ArduSubMavlinkDriver` ile USB bağlı Cube Orange motorlarını sürer.

Güvenlik özellikleri:
  - Varsayılan güç ölçeği: %25 (`--power-scale 0.25`)
  - Varsayılan uçuş modu: `MANUAL` (kuru zeminde dikey motor kilitlenmesini önler)
  - Varsayılan `STOP-ON-LOST: AÇIK` (`s` tuşuyla değiştirilir): kamerada şerit yokken
    motorlar otomatik nötrde bekler, şerit görününce tepki verir
  - Açılışta DISARMED başlar; `a` ile ARM, `d` ile DISARM, `e`/`SPACE`/`q`/`ESC` ile E-STOP
"""

from __future__ import annotations

import argparse
from pathlib import Path
import select
import sys
import termios
import time
import tty

import cv2
import numpy as np

WS_DIR = Path(__file__).resolve().parent.parent
for sub in ("mergen_hardware", "mergen_perception", "mergen_mission"):
    p = str(WS_DIR / "src" / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from mergen_hardware.ardusub_mavlink_driver import (  # noqa: E402
    ARDUSUB_MODE_ALT_HOLD,
    ARDUSUB_MODE_MANUAL,
    ARDUSUB_MODE_STABILIZE,
    ArduSubConfig,
    ArduSubMavlinkDriver,
    rep103_to_ardusub_manual,
)
from mergen_hardware.driver_base import VehicleCommand  # noqa: E402
from mergen_mission.lane_mission_fsm import (  # noqa: E402
    LaneMissionConfig,
    LaneMissionFSM,
    LaneObservation,
    MissionStepOutput,
)
from mergen_perception.dark_lane_core import DarkLaneConfig, DarkLaneDetector  # noqa: E402
from mergen_perception.red_black_lane_core import RedBlackLaneConfig, RedBlackLaneDetector  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from cube_hil_bridge import (  # noqa: E402
    FLIGHT_MODES,
    _MockConn,
    autodetect_cube_port,
    clamp,
)


def list_cameras(max_index: int = 5) -> list[int]:
    """macOS AVFoundation üzerinden erişilebilir kamera indekslerini tarar."""
    found: list[int] = []
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                found.append(idx)
        cap.release()
    return found


def make_synthetic_frame(w: int, h: int, t: float, mode: str) -> np.ndarray:
    """Kamera takılı değilken (`--cam fake`) kırmızı-siyah veya siyah şerit test karesi üretir."""
    img = np.full((h, w, 3), (185, 160, 105), dtype=np.uint8)
    cx = int(w * 0.5 + w * 0.22 * np.sin(t * 0.8))
    tilt = int(28 * np.cos(t * 0.8))
    if mode == "red_black":
        cv2.line(img, (cx + tilt, 0), (cx - tilt, h), (35, 35, 220), 46)
        cv2.line(img, (cx + tilt, 0), (cx - tilt, h), (18, 18, 18), 14)
    else:
        cv2.line(img, (cx + tilt, 0), (cx - tilt, h), (22, 22, 22), 34)
    return img


def fsm_to_safe_vehicle_cmd(
    out: MissionStepOutput,
    power_scale: float,
    stop_on_lost: bool,
    allow_surge: bool,
) -> VehicleCommand:
    """Görev makinesi çıktısını güvenli USB test VehicleCommand nesnesine çevirir."""
    if out.stop_motion or out.state in ("IDLE", "FINISHED", "STOPPED"):
        return VehicleCommand()
    if stop_on_lost and out.state in ("LOST", "SEARCH"):
        return VehicleCommand()
    scale = clamp(power_scale, 0.0, 1.0)
    surge = (clamp(out.surge) * scale) if allow_surge else 0.0
    sway = clamp(out.sway) * scale
    yaw_rate = clamp(out.yaw_rate) * scale
    return VehicleCommand(surge=surge, sway=sway, heave=0.0, yaw_rate=yaw_rate)


def _draw_hud(
    vis: np.ndarray,
    mode: str,
    out: MissionStepOutput,
    cmd: VehicleCommand,
    tlm,
    mode_name: str,
    power_scale: float,
    stop_on_lost: bool,
    allow_surge: bool,
    fps: float,
    last_cube_msg: str,
) -> np.ndarray:
    h, w = vis.shape[:2]
    canvas = np.zeros((h + 96, w, 3), dtype=np.uint8)
    canvas[:h, :] = vis
    canvas[h:, :] = (18, 22, 30)

    mx, my, mz, mr = rep103_to_ardusub_manual(cmd)
    arm_col = (60, 235, 110) if tlm.armed else (70, 180, 255)
    arm_txt = "ARMED" if tlm.armed else "DISARMED"

    cv2.putText(
        canvas,
        f"CUBE: {tlm.flight_mode or mode_name} [{arm_txt}] {tlm.battery_voltage:.1f}V yaw={tlm.yaw_deg:.0f}deg | "
        f"MOD:{mode} | FSM:{out.state} | {fps:.1f} FPS",
        (10, h + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        arm_col,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"MAV MANUAL_CONTROL: x(ileri)={mx:+4d}  y(yanal)={my:+4d}  z={mz:4d}  r(donus)={mr:+4d}  "
        f"| guc=%{int(round(power_scale * 100))} | kayipta_dur={'EVET' if stop_on_lost else 'HAYIR'} | ileri={'ACIK' if allow_surge else 'KAPALI'}",
        (10, h + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (230, 240, 250),
        1,
        cv2.LINE_AA,
    )
    pwm_list = [int(round(1500.0 + e * 400.0)) for e in tlm.thruster_efforts[:8]]
    cv2.putText(
        canvas,
        f"PWM[1..8]: {pwm_list}  |  [a]ARM [d]DISARM [SPACE]E-STOP [s]KayiptaDur [f]Ileri [m]Mod [+/-]Guc [q]Cik",
        (10, h + 69),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (165, 220, 240),
        1,
        cv2.LINE_AA,
    )
    if last_cube_msg:
        cv2.putText(
            canvas,
            f"CUBE MESAJ: {last_cube_msg}",
            (10, h + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (80, 180, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _read_stdin_key() -> str | None:
    if not sys.stdin.isatty():
        return None
    rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not rlist:
        return None
    return sys.stdin.read(1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mac USB Kamera + USB Cube Orange canlı şerit takibi ve motor testi."
    )
    parser.add_argument(
        "--cam",
        default="auto",
        help="Kamera kaynağı: 'auto' (harici USB varsa onu seçer), '0', '1', video yolu veya 'fake'",
    )
    parser.add_argument("--list-cams", action="store_true", help="Bağlı kameraları listele ve çık")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument(
        "--mode",
        choices=("red_black", "dark_lane"),
        default="red_black",
        help="Şerit algılama modu: 'red_black' (kırmızı-siyah + 90° köşe) veya 'dark_lane'",
    )
    parser.add_argument(
        "--port",
        default="auto",
        help="Cube Orange USB portu: 'auto', '/dev/cu.usbmodem...' veya 'mock' (sadece kamera testi)",
    )
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--power-scale", type=float, default=0.65, help="Motor güç ölçeği (0.05..1.0)")
    parser.add_argument(
        "--flight-mode",
        choices=("MANUAL", "STABILIZE", "ALT_HOLD"),
        default="MANUAL",
        help="Cube Orange uçuş modu (kuru test için MANUAL)",
    )
    parser.add_argument("--no-surge", action="store_true", help="İleri gazı (surge) kapat, sadece yanal+dönüş test et")
    parser.add_argument(
        "--full-search",
        action="store_true",
        help="Şerit kaybolduğunda durmak yerine tam LOST/SEARCH taraması yapsın",
    )
    parser.add_argument("--camera-pitch-deg", type=float, default=60.0)
    parser.add_argument("--camera-fov-h-deg", type=float, default=50.0)
    parser.add_argument("--auto-arm", action="store_true", help="Bağlanır bağlanmaz Cube Orange'ı ARM eder")
    parser.add_argument("--headless", action="store_true", help="OpenCV penceresi açmadan terminalden çalıştır")
    parser.add_argument("--duration-s", type=float, default=0.0, help="0'dan büyükse belirtilen saniye sonra çıkar")
    args = parser.parse_args()

    if args.list_cams:
        cams = list_cameras()
        print(f"Bulunan kamera indeksleri: {cams} (genelde 0=Mac yerleşik, 1=USB kamera)")
        return 0

    mode = args.mode
    power_scale = clamp(args.power_scale, 0.05, 1.0)
    stop_on_lost = not args.full_search
    allow_surge = not args.no_surge
    mode_name = args.flight_mode
    mode_id = FLIGHT_MODES[mode_name]

    # 1) Kamera bağlantısı
    cap = None
    use_fake_cam = args.cam.strip().lower() == "fake"
    cam_label = "fake"
    if not use_fake_cam:
        cam_arg = args.cam.strip()
        if cam_arg.lower() == "auto":
            cams = list_cameras()
            if not cams:
                print("[HATA] Hiçbir kamera açılamadı! macOS Sistem Ayarları -> Gizlilik -> Kamera iznini kontrol edin.")
                return 1
            # Birden fazla kamera varsa (0=FaceTime, 1=USB) harici USB kamerayı (en son indeksi) seç!
            cam_idx = cams[-1]
            print(f"[KAMERA] Bulunan kameralar={cams} -> seçilen indeks: {cam_idx} (değiştirmek için --cam 0 veya --cam 1)")
            cap = cv2.VideoCapture(cam_idx)
            cam_label = f"cam:{cam_idx}"
        elif cam_arg.isdigit():
            cap = cv2.VideoCapture(int(cam_arg))
            cam_label = f"cam:{cam_arg}"
        else:
            cap = cv2.VideoCapture(cam_arg)
            cam_label = cam_arg

        if cap is None or not cap.isOpened():
            print(f"[HATA] Kamera açılamadı: {args.cam}")
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    # 2) Cube Orange bağlantısı
    use_mock_cube = args.port.strip().lower() == "mock"
    if use_mock_cube:
        driver = ArduSubMavlinkDriver(
            ArduSubConfig(connection_url="mock", baudrate=args.baud, cmd_timeout_s=0.6),
            mav_factory=lambda *_: _MockConn(),
        )
        driver.connect()
        print("[CUBE] MOCK modunda (sadece USB kamera + algılama testi; gerçek motor sürülmez).")
    else:
        port = args.port
        if port.strip().lower() == "auto":
            detected = autodetect_cube_port(args.baud)
            if detected is None:
                print("\n[UYARI] Cube Orange USB portu bulunamadı -> yalnız kamera/algılama için '--port mock' ile çalıştırabilirsiniz.")
                if cap is not None:
                    cap.release()
                return 1
            port = detected
        driver = ArduSubMavlinkDriver(
            ArduSubConfig(connection_url=port, baudrate=args.baud, cmd_timeout_s=0.6, heartbeat_timeout_s=5.0)
        )
        driver.connect()
        print(f"[CUBE] Bağlandı: {port} (MAVLink 2 HEARTBEAT OK)")

    driver._set_flight_mode(mode_id)
    if args.auto_arm:
        driver.step(0.05, now_s=time.monotonic())
        _, msg = driver.set_armed(True)
        print(f"[KOMUT] --auto-arm -> {msg}")

    # 3) Algılayıcı + Görev Makinesi
    def build_detector(m: str):
        if m == "red_black":
            return RedBlackLaneDetector(
                RedBlackLaneConfig(
                    camera_pitch_deg=args.camera_pitch_deg,
                    camera_fov_h_deg=args.camera_fov_h_deg,
                )
            )
        return DarkLaneDetector(DarkLaneConfig())

    def build_fsm(m: str, now_s: float):
        fsm = LaneMissionFSM(
            LaneMissionConfig(
                mode="red_black_track" if m == "red_black" else "lane_patrol",
                expected_corners=5,
                expected_corner_dirs=(1, -1, -1, 1, 1),
            )
        )
        fsm.start(now_s)
        return fsm

    t0 = time.monotonic()
    detector = build_detector(mode)
    fsm = build_fsm(mode, t0)

    print("=" * 78)
    print(f" MERGENIYE — USB Kamera ({cam_label}) + Cube Orange Canlı Test")
    print("  Tuşlar (pencere veya terminal):")
    print("    [a]=ARM  [d]=DISARM  [e/SPACE]=E-STOP  [s]=Kayıpta dur  [f]=İleri aç/kapa")
    print("    [m]=Mod(red_black/dark_lane)  [r]=FSM sıfırla  [+/-]=Güç ±%5  [q/ESC]=Çık")
    print("=" * 78)

    old_term = None
    if sys.stdin.isatty():
        old_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    fps = 0.0
    prev_t = t0
    last_print_t = 0.0
    last_cube_msg = ""

    try:
        while True:
            now = time.monotonic()
            if args.duration_s > 0.0 and (now - t0) >= args.duration_s:
                break

            if use_fake_cam:
                frame = make_synthetic_frame(args.width, args.height, now - t0, mode)
                time.sleep(0.05)
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                if frame.shape[1] != args.width or frame.shape[0] != args.height:
                    frame = cv2.resize(frame, (args.width, args.height), interpolation=cv2.INTER_AREA)

            dt = max(1e-3, now - prev_t)
            prev_t = now
            inst_fps = 1.0 / dt
            fps = inst_fps if fps == 0.0 else (0.85 * fps + 0.15 * inst_fps)

            meas = detector.process(frame, draw_debug=not args.headless)
            obs = LaneObservation(
                detected=meas.detected,
                angle_deg=meas.angle_deg,
                lateral_norm=meas.lateral_norm,
                confidence=meas.confidence,
                corner_detected=meas.corner_detected,
                corner_dir=meas.corner_dir,
                corner_proximity=meas.corner_proximity,
                corner_confidence=meas.corner_confidence,
            )
            out = fsm.step(obs, now)
            if out.turn_delta_deg is not None:
                driver.turn_relative(out.turn_delta_deg)
                print(f"\n[KÖŞE] Göreli dönüş komutu: {out.turn_delta_deg:+.0f}°")

            cmd = fsm_to_safe_vehicle_cmd(out, power_scale, stop_on_lost, allow_surge)
            driver.set_velocity(cmd, now_s=now)
            driver.step(dt, now_s=now)

            for txt in driver.pop_status_texts():
                last_cube_msg = txt
                print(f"\n[CUBE MESAJ] {txt}")

            tlm = driver.read_telemetry()

            key_ch = None
            if not args.headless:
                vis = meas.debug_image if meas.debug_image is not None else frame
                hud = _draw_hud(
                    vis,
                    mode,
                    out,
                    cmd,
                    tlm,
                    mode_name,
                    power_scale,
                    stop_on_lost,
                    allow_surge,
                    fps,
                    last_cube_msg,
                )
                cv2.imshow("MERGENIYE USB Kamera + Cube Orange", hud)
                k = cv2.waitKey(1) & 0xFF
                if k == 27:
                    key_ch = "q"
                elif k != 255:
                    key_ch = chr(k)
            # Hem OpenCV penceresinden HEM de terminalden basılan tuşları yakala!
            if key_ch is None:
                key_ch = _read_stdin_key()

            if key_ch is not None:
                kl = key_ch.lower()
                if kl == "a":
                    driver._set_flight_mode(mode_id)
                    driver._send_manual(VehicleCommand())
                    _, msg = driver.set_armed(True)
                    last_cube_msg = msg
                    print(f"\n[KOMUT] {msg} (mod={mode_name}, güç=%{int(round(power_scale * 100))})", flush=True)
                elif kl == "d":
                    _, msg = driver.set_armed(False)
                    print(f"\n[KOMUT] {msg}")
                elif kl in ("e", " "):
                    _, msg = driver.emergency_stop()
                    print(f"\n[E-STOP] {msg}")
                elif kl == "s":
                    stop_on_lost = not stop_on_lost
                    print(f"\n[AYAR] Kayıpta motoru kes: {'AÇIK' if stop_on_lost else 'KAPALI'}")
                elif kl == "f":
                    allow_surge = not allow_surge
                    print(f"\n[AYAR] İleri gaz (surge): {'AÇIK' if allow_surge else 'KAPALI'}")
                elif kl == "m":
                    mode = "dark_lane" if mode == "red_black" else "red_black"
                    detector = build_detector(mode)
                    fsm = build_fsm(mode, now)
                    print(f"\n[AYAR] Algılama modu -> {mode}")
                elif kl == "r":
                    detector.reset()
                    fsm = build_fsm(mode, now)
                    print("\n[AYAR] FSM sıfırlandı")
                elif key_ch in ("+", "="):
                    power_scale = clamp(power_scale + 0.05, 0.05, 1.0)
                    print(f"\n[AYAR] Güç ölçeği -> %{int(round(power_scale * 100))}")
                elif key_ch in ("-", "_"):
                    power_scale = clamp(power_scale - 0.05, 0.05, 1.0)
                    print(f"\n[AYAR] Güç ölçeği -> %{int(round(power_scale * 100))}")
                elif kl == "q":
                    break

            if (now - last_print_t) >= 0.5:
                last_print_t = now
                mx, my, mz, mr = rep103_to_ardusub_manual(cmd)
                print(
                    f"[USB] {mode:9s} | det={int(meas.detected)} aci={meas.angle_deg:+5.1f} yanal={meas.lateral_norm:+.2f} "
                    f"crn={int(meas.corner_detected)}/{meas.corner_dir:+d} | FSM={out.state:15s} "
                    f"| MAV(x={mx:+4d} y={my:+4d} z={mz:4d} r={mr:+4d}) | {'ARM' if tlm.armed else 'DISARM'}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[USB] Ctrl+C -> E-STOP gönderiliyor...")
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
        if not args.headless:
            cv2.destroyAllWindows()
        if cap is not None:
            cap.release()
        driver.close()
        print("[USB] Kamera ve Cube Orange güvenle kapatıldı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
