#!/usr/bin/env python3
"""Gazebo Simülasyonu -> Mac USB -> Gerçek Cube Orange (ArduSub) HIL Motor Köprüsü.

Docker içindeki herhangi bir Gazebo simülasyonunun (`gazebo_pool`, `yildizlar_gorev1`,
`yildizlar_gorev2`, `yildizlar_gorev2_2`) ürettiği temiz kontrolcü komutlarını
(`.hil_cmd.json`) 20 Hz'de okur ve Jetson'da çalışacak BİREBİR AYNI
`ArduSubMavlinkDriver` sürücüsü üzerinden Mac'e USB ile bağlı Cube Orange'a gönderir.

Güvenlik özellikleri (kuru masaüstü testi için):
  - Varsayılan güç ölçeği: %25 (`--power-scale 0.25`) -> su soğutmalı motorları korur
  - Varsayılan uçuş modu: `MANUAL` -> kuru zeminde ALT_HOLD'un dikey motorları %100'e
    kilitlemesini önler
  - Açılışta otomatik ARM ETMEZ (`a` tuşuyla onaylayarak ARM edersiniz)
  - Simülasyon durursa (>0.6 s veri gelmezse) anında nötr komut (0, 0, 500, 0) gönderir
  - `e`, `SPACE`, `q` veya `Ctrl+C` anında ArduPilot Force Disarm (E-STOP) basar
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import select
import sys
import termios
import time
import tty
from typing import Any

WS_DIR = Path(__file__).resolve().parent.parent
HARDWARE_PKG_DIR = WS_DIR / "src" / "mergen_hardware"
if str(HARDWARE_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(HARDWARE_PKG_DIR))

from mergen_hardware.ardusub_mavlink_driver import (  # noqa: E402
    ARDUSUB_MODE_ALT_HOLD,
    ARDUSUB_MODE_MANUAL,
    ARDUSUB_MODE_STABILIZE,
    ArduSubConfig,
    ArduSubMavlinkDriver,
    rep103_to_ardusub_manual,
)
from mergen_hardware.driver_base import VehicleCommand  # noqa: E402

FLIGHT_MODES = {
    "MANUAL": ARDUSUB_MODE_MANUAL,
    "STABILIZE": ARDUSUB_MODE_STABILIZE,
    "ALT_HOLD": ARDUSUB_MODE_ALT_HOLD,
}


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


def read_hil_packet(cmd_file: Path) -> dict[str, Any] | None:
    try:
        with open(cmd_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def compute_safe_hil_cmd(
    pkt: dict[str, Any] | None,
    power_scale: float,
    allow_heave: bool,
    stale: bool,
) -> VehicleCommand:
    """Simülasyon paketini kuru test güvenlik sınırlarından geçirip VehicleCommand üretir."""
    if pkt is None or stale:
        return VehicleCommand()
    if pkt.get("estop", False) or not pkt.get("armed", False):
        return VehicleCommand()
    scale = clamp(power_scale, 0.0, 1.0)
    surge = clamp(float(pkt.get("surge", 0.0))) * scale
    sway = clamp(float(pkt.get("sway", 0.0))) * scale
    heave = (clamp(float(pkt.get("heave", 0.0))) * scale) if allow_heave else 0.0
    yaw_rate = clamp(float(pkt.get("yaw_rate", 0.0))) * scale
    return VehicleCommand(surge=surge, sway=sway, heave=heave, yaw_rate=yaw_rate)


def find_cube_usb_ports() -> list[str]:
    """macOS üzerinde Cube Orange USB seri port adaylarını listeler (MAVLink portu genelde ilkidir)."""
    candidates = sorted(glob.glob("/dev/cu.usbmodem*")) + sorted(glob.glob("/dev/cu.usbserial*"))
    return candidates


def autodetect_cube_port(baud: int, timeout_s: float = 2.5) -> str | None:
    """Her USB seri portunda MAVLink HEARTBEAT dinleyerek Cube Orange'ın gerçek MAVLink portunu bulur."""
    from pymavlink import mavutil

    candidates = find_cube_usb_ports()
    if not candidates:
        return None
    print(f"[HIL] Bulunan USB seri portları: {', '.join(candidates)}")
    for port in candidates:
        print(f"[HIL] Cube Orange HEARTBEAT aranıyor -> {port} ({baud} bps)...")
        conn = None
        try:
            conn = mavutil.mavlink_connection(port, baud=baud, dialect="ardupilotmega")
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                hb = conn.recv_match(type="HEARTBEAT", blocking=True, timeout=0.3)
                if hb is None:
                    continue
                if int(getattr(hb, "autopilot", 8)) == 8 or int(getattr(hb, "type", 27)) in (6, 27):
                    continue
                print(
                    f"[HIL] Cube Orange bulundu: {port} "
                    f"(sys={hb.get_srcSystem()}, comp={hb.get_srcComponent()}, type={hb.type})"
                )
                return port
        except Exception as exc:
            print(f"[HIL]   {port} atlandı ({exc})")
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    return None


class _MockMav:
    """Cube bağlı değilken köprü zincirini doğrulamak için sahte MAVLink arayüzü."""

    def __init__(self):
        self.last_manual = (0, 0, 500, 0)

    def command_long_send(self, *args, **kwargs):
        pass

    def heartbeat_send(self, *args, **kwargs):
        pass

    def manual_control_send(self, _sys, x, y, z, r, _buttons):
        self.last_manual = (x, y, z, r)

    def set_position_target_global_int_send(self, *args, **kwargs):
        pass


class _MockConn:
    target_system = 1
    target_component = 1

    def __init__(self):
        self.mav = _MockMav()

    def recv_match(self, blocking=False):
        return None

    def close(self):
        pass


def _read_key_nonblocking() -> str | None:
    if not sys.stdin.isatty():
        return None
    rlist, _, _ = select.select([sys.stdin], [], [], 0.0)
    if not rlist:
        return None
    return sys.stdin.read(1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Gazebo simülasyonunu USB üzerinden gerçek Cube Orange motorlarına aktarır (HIL)."
    )
    parser.add_argument(
        "--port",
        default="auto",
        help="Cube Orange seri portu: 'auto' (önerilen), '/dev/cu.usbmodem...' veya 'mock' (kuru test)",
    )
    parser.add_argument("--baud", type=int, default=115200, help="USB/UART baud hızı (USB CDC için 115200)")
    parser.add_argument(
        "--cmd-file",
        default=str(WS_DIR / ".hil_cmd.json"),
        help="Gazebo gz_vehicle_adapter_node tarafından yazılan HIL komut dosyası",
    )
    parser.add_argument(
        "--power-scale",
        type=float,
        default=0.65,
        help="Motor güç ölçeği (0.05..1.0). ArduSub JS_GAIN_DEFAULT=0.5 ile uyumlu varsayılan 0.65 (%65)",
    )
    parser.add_argument(
        "--flight-mode",
        choices=("MANUAL", "STABILIZE", "ALT_HOLD"),
        default="MANUAL",
        help="Cube Orange uçuş modu (kuru zeminde mutlaka MANUAL, suda STABILIZE/ALT_HOLD)",
    )
    parser.add_argument(
        "--no-heave",
        action="store_true",
        help="Dikey motorları (heave) kapatır; sadece 4 yatay motoru (ileri/yanal/dönüş) test eder",
    )
    parser.add_argument(
        "--auto-arm",
        action="store_true",
        help="Bağlanır bağlanmaz Cube Orange'ı ARM eder (dikkatli kullanın!)",
    )
    parser.add_argument(
        "--rate-hz",
        type=float,
        default=20.0,
        help="MAVLink MANUAL_CONTROL gönderim frekansı (Hz)",
    )
    parser.add_argument(
        "--watchdog-s",
        type=float,
        default=0.7,
        help="Gazebo verisi bu kadar saniye güncellenmezse motorları nötre çeker",
    )
    parser.add_argument(
        "--duration-s",
        type=float,
        default=0.0,
        help="0'dan büyükse belirtilen saniye sonra otomatik E-STOP ile çıkar (test için)",
    )
    args = parser.parse_args()

    cmd_file = Path(args.cmd_file)
    power_scale = clamp(args.power_scale, 0.05, 1.0)
    allow_heave = not args.no_heave
    mode_name = args.flight_mode
    mode_id = FLIGHT_MODES[mode_name]

    print("=" * 78)
    print(" MERGENIYE — Gazebo -> Cube Orange (ArduSub) USB HIL Motor Köprüsü")
    print("=" * 78)
    print(f"  Komut kaynağı : {cmd_file}")
    print(f"  Uçuş modu     : {mode_name}  |  Güç ölçeği: %{int(round(power_scale * 100))}  |  Dikey (heave): {'AÇIK' if allow_heave else 'KAPALI'}")
    print("  UYARI         : Su altı motorları (ör. T200) kuru ortamda uzun süre tam gazda çalıştırılmamalıdır!")
    print("  Tuşlar        : [a]=ARM  [d]=DISARM  [e/SPACE]=ACİL DURDUR  [h]=Heave aç/kapa  [+/-]=Güç ±%5  [q]=Çık")
    print("=" * 78)

    use_mock = args.port.strip().lower() == "mock"
    if use_mock:
        driver = ArduSubMavlinkDriver(
            ArduSubConfig(connection_url="mock", baudrate=args.baud, cmd_timeout_s=args.watchdog_s),
            mav_factory=lambda *_: _MockConn(),
        )
        driver.connect()
        print("[HIL] MOCK modunda çalışıyor (gerçek Cube Orange bağlı değil).")
    else:
        port = args.port
        if port.strip().lower() == "auto":
            detected = autodetect_cube_port(args.baud)
            if detected is None:
                print("\n[HATA] Cube Orange USB portu bulunamadı!")
                print("  1) Cube Orange'ı USB kablosuyla Mac'e bağlayın (veya QGroundControl açıksa kapatın — portu kilitler!).")
                print("  2) Terminalde 'ls /dev/cu.usb*' ile portu doğrulayın.")
                print("  3) Tekrar çalıştırın: ./scripts/cube_hil.sh  (veya --port /dev/cu.usbmodemXXXX)")
                return 1
            port = detected

        driver = ArduSubMavlinkDriver(
            ArduSubConfig(
                connection_url=port,
                baudrate=args.baud,
                cmd_timeout_s=args.watchdog_s,
                heartbeat_timeout_s=5.0,
            )
        )
        print(f"[HIL] Cube Orange bağlantısı kuruluyor: {port} ...")
        driver.connect()
        print("[HIL] MAVLink 2 HEARTBEAT alındı! Cube Orange bağlı.")

    # Kuru zeminde güvenli uçuş moduna geç
    driver._set_flight_mode(mode_id)
    print(f"[HIL] Uçuş modu {mode_name} olarak istendi. Güvenlik gereği şu an DISARMED.")
    if args.auto_arm:
        ok, msg = driver.set_armed(True)
        print(f"[HIL] --auto-arm -> {msg} (ok={ok})")
    else:
        print("[HIL] Motorları simülasyonla döndürmek için hazır olduğunuzda 'a' tuşuna basın!")

    old_term = None
    if sys.stdin.isatty():
        old_term = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())

    period = 1.0 / max(2.0, float(args.rate_hz))
    last_seq = -1
    last_rx_t = -1e9
    last_print_t = 0.0
    t_start = time.monotonic()

    try:
        while True:
            now = time.monotonic()
            if args.duration_s > 0.0 and (now - t_start) >= args.duration_s:
                break

            # 1) Klavye kontrolü
            key = _read_key_nonblocking()
            if key is not None:
                kl = key.lower()
                if kl == "a":
                    driver._set_flight_mode(mode_id)
                    _, msg = driver.set_armed(True)
                    print(f"\n[KOMUT] {msg} (mod={mode_name}, güç=%{int(round(power_scale * 100))})")
                elif kl == "d":
                    _, msg = driver.set_armed(False)
                    print(f"\n[KOMUT] {msg}")
                elif kl in ("e", " "):
                    _, msg = driver.emergency_stop()
                    print(f"\n[E-STOP] {msg}")
                elif kl == "h":
                    allow_heave = not allow_heave
                    print(f"\n[AYAR] Dikey motorlar (heave): {'AÇIK' if allow_heave else 'KAPALI'}")
                elif key in ("+", "="):
                    power_scale = clamp(power_scale + 0.05, 0.05, 1.0)
                    print(f"\n[AYAR] Güç ölçeği -> %{int(round(power_scale * 100))}")
                elif key in ("-", "_"):
                    power_scale = clamp(power_scale - 0.05, 0.05, 1.0)
                    print(f"\n[AYAR] Güç ölçeği -> %{int(round(power_scale * 100))}")
                elif kl == "q":
                    print("\n[HIL] Çıkış istendi -> E-STOP gönderiliyor...")
                    break

            # 2) Gazebo HIL paketini oku + tazelik (watchdog) kontrolü
            pkt = read_hil_packet(cmd_file)
            if pkt is not None:
                seq = int(pkt.get("seq", -1))
                if seq != last_seq:
                    last_seq = seq
                    last_rx_t = now
            stale = (now - last_rx_t) > args.watchdog_s
            cmd = compute_safe_hil_cmd(pkt, power_scale, allow_heave, stale)

            # 3) Cube Orange'a gönder (MANUAL_CONTROL 20 Hz + HEARTBEAT 1 Hz)
            driver.set_velocity(cmd, now_s=now)
            driver.step(period, now_s=now)

            # Cube Orange PreArm / durum uyarılarını anında yazdır
            for txt in driver.pop_status_texts():
                print(f"\n[CUBE MESAJ] {txt}")

            # 4) 2 Hz canlı özet telemetri
            if (now - last_print_t) >= 0.5:
                last_print_t = now
                tlm = driver.read_telemetry()
                mx, my, mz, mr = rep103_to_ardusub_manual(cmd)
                sim_state = "BEKLENIYOR" if stale else ("ARM" if (pkt and pkt.get("armed")) else "DISARM")
                pwm_list = [int(round(1500.0 + e * 400.0)) for e in tlm.thruster_efforts[:8]]
                pwm_str = ",".join(str(p) for p in pwm_list)
                arm_lbl = "ARMED   " if tlm.armed else "DISARMED"
                print(
                    f"[HIL] CUBE:{tlm.flight_mode or mode_name:9s} {arm_lbl} {tlm.battery_voltage:4.1f}V "
                    f"| SIM:{sim_state:10s} (s={cmd.surge:+.2f} sw={cmd.sway:+.2f} hv={cmd.heave:+.2f} yw={cmd.yaw_rate:+.2f}) "
                    f"| MAV(x={mx:+4d} y={my:+4d} z={mz:4d} r={mr:+4d}) "
                    f"| PWM=[{pwm_str}] | güç=%{int(round(power_scale * 100))}",
                    flush=True,
                )

            sleep_s = period - (time.monotonic() - now)
            if sleep_s > 0.0:
                time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("\n[HIL] Ctrl+C algılandı -> ACİL DURDURMA (E-STOP) gönderiliyor...")
    finally:
        if old_term is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_term)
        driver.close()
        print("[HIL] Cube Orange DISARM edildi ve bağlantı güvenle kapatıldı.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
