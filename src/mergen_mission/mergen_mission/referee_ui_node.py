"""TEKNOFEST 2026 Yıldızlar — Görev 1 Hakem Kullanıcı Arayüzü (Web Sunucusu + ROS 2 Düğümü).

Şartname Sayfa 14-15 gereksinimi:
  Hakemler bu arayüzden 3 waypoint koordinatını (enlem, boylam) ve her biri için
  `Kamera: Açık / Kapalı` konfigürasyonunu seçerek araca yükler.
  Tarayıcıdan açılır: http://127.0.0.1:8090 (ek bağımlılık gerektirmez, saf stdlib http.server).
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.parse

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import SetBool, Trigger

HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MERGENIYE — TEKNOFEST 2026 Yıldızlar Görev 1 Arayüzü</title>
<style>
  :root { --bg:#09131f; --card:#102033; --border:#1f3b5b; --green:#18b865; --red:#e04444; --cyan:#38bdf8; --text:#e8f1fa; --muted:#8aa6c4; }
  * { box-sizing:border-box; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:20px; }
  .wrap { max-width:1060px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; margin-bottom:18px; border-bottom:1px solid var(--border); padding-bottom:12px; }
  h1 { margin:0; font-size:21px; color:var(--cyan); }
  .sub { font-size:13px; color:var(--muted); margin-top:4px; }
  .grid { display:grid; grid-template-columns: 1.25fr 1fr; gap:16px; }
  @media (max-width:860px){ .grid{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h2 { margin:0 0 12px 0; font-size:16px; color:#fff; }
  .wp-row { display:grid; grid-template-columns: 95px 1fr 1fr 164px; gap:8px; align-items:center; background:#0b1827; border:1px solid var(--border); border-radius:10px; padding:10px; margin-bottom:10px; }
  .wp-tag { background:#1c7a45; color:#fff; font-weight:700; text-align:center; padding:8px 6px; border-radius:8px; font-size:13px; }
  input { width:100%; background:#07111c; border:1px solid #2b4a6f; color:#fff; padding:8px; border-radius:6px; font-size:13px; }
  .cam-grp { display:flex; gap:4px; background:#152c4a; padding:4px; border-radius:8px; }
  .cam-btn { flex:1; border:none; padding:7px 4px; border-radius:6px; font-weight:700; font-size:12px; cursor:pointer; background:transparent; color:var(--muted); }
  .cam-btn.on.active { background:var(--green); color:#041a0d; }
  .cam-btn.off.active { background:var(--red); color:#fff; }
  .btn-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; }
  button.act { border:none; border-radius:8px; padding:10px 14px; font-weight:700; cursor:pointer; font-size:13px; }
  .b-preset { background:#1e3a5f; color:#cde5ff; }
  .b-load { background:var(--cyan); color:#041524; }
  .b-start { background:var(--green); color:#031c0e; }
  .b-estop { background:var(--red); color:#fff; }
  .stat-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-bottom:12px; }
  .stat { background:#0b1827; border:1px solid var(--border); border-radius:8px; padding:10px; }
  .stat .k { font-size:11px; color:var(--muted); text-transform:uppercase; }
  .stat .v { font-size:16px; font-weight:700; margin-top:3px; }
  .pill { display:inline-block; padding:3px 8px; border-radius:999px; font-size:11px; font-weight:700; }
  .p-ok { background:#124429; color:#5ef0a1; }
  .p-warn { background:#4a2b0d; color:#fbbf24; }
  .p-no { background:#45171d; color:#f87171; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { padding:7px 6px; border-bottom:1px solid var(--border); text-align:left; }
  th { color:var(--muted); font-weight:600; }
  .gallery { display:grid; grid-template-columns:repeat(auto-fill, minmax(170px,1fr)); gap:10px; margin-top:12px; }
  .photo-card { background:#0b1827; border:1px solid var(--border); border-radius:8px; overflow:hidden; }
  .photo-card img { width:100%; display:block; }
  .photo-card .cap { padding:6px 8px; font-size:11px; color:var(--cyan); }
  #msg { margin-top:10px; font-size:13px; min-height:20px; color:#7dd3fc; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MERGENIYE — Görev 1 Kullanıcı Arayüzü</h1>
      <div class="sub">TEKNOFEST 2026 Yıldızlar · 3 Karesel Waypoint + Koşullu Kamera Konfigürasyonu (DVL'siz: Ölü Hesap + Ping360 + Yüzey GPS)</div>
    </div>
    <div id="badge" class="pill p-warn">BAĞLANIYOR...</div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>Hakem Görev Planı Girişi</h2>
      <div id="wp-list"></div>
      <div class="btn-row">
        <button class="act b-preset" onclick="fillPreset('abc')">Hazır Parkur (A → B → C)</button>
        <button class="act b-preset" onclick="fillPreset('rand')">Rastgele Sıra &amp; Kamera</button>
      </div>
      <div class="btn-row">
        <button class="act b-load" onclick="loadPlan()">1. Araca Yükle</button>
        <button class="act b-start" onclick="startMission()">2. ARM Et ve Görevi Başlat</button>
        <button class="act b-estop" onclick="sendEstop()">ACİL DURDUR (E-STOP)</button>
      </div>
      <div id="msg"></div>
    </div>

    <div class="card">
      <h2>Canlı Görev &amp; Puan Durumu</h2>
      <div class="stat-grid">
        <div class="stat"><div class="k">Aktif Durum</div><div class="v" id="st-state">-</div></div>
        <div class="stat"><div class="k">GPS Durumu</div><div class="v" id="st-gps">-</div></div>
        <div class="stat"><div class="k">Derinlik / Pusula</div><div class="v" id="st-dp">-</div></div>
        <div class="stat"><div class="k">Ping360 4-Halat</div><div class="v" id="st-sonar">-</div></div>
        <div class="stat"><div class="k">Geçen / Kalan Süre</div><div class="v" id="st-time">-</div></div>
        <div class="stat"><div class="k">Tahmini Puan (GP+SP)</div><div class="v" id="st-score">-</div></div>
      </div>
      <table>
        <thead><tr><th>WP</th><th>Kamera</th><th>Ulaşım</th><th>Fotoğraf</th><th>GPS Sıfır</th></tr></thead>
        <tbody id="wp-table"></tbody>
      </table>
    </div>
  </div>

  <div class="card" style="margin-top:16px;">
    <h2>Çekilen Waypoint Fotoğrafları (Yalnızca Kamera=Açık Olanlar)</h2>
    <div id="gallery" class="gallery"><div style="color:var(--muted);font-size:13px;">Henüz fotoğraf çekilmedi.</div></div>
  </div>
</div>

<script>
const PRESETS = __PRESETS_JSON__;
let formWps = JSON.parse(JSON.stringify(PRESETS));

function renderForm() {
  const box = document.getElementById('wp-list');
  box.innerHTML = '';
  formWps.forEach((w, i) => {
    const row = document.createElement('div');
    row.className = 'wp-row';
    row.innerHTML = `
      <div class="wp-tag">Waypoint ${i+1}<br/><span style="font-weight:400;font-size:11px;">${w.code || ''}</span></div>
      <div><label style="font-size:11px;color:#8aa6c4;">Enlem (Lat)</label>
        <input type="number" step="0.000001" value="${w.lat}" onchange="formWps[${i}].lat=parseFloat(this.value)"/></div>
      <div><label style="font-size:11px;color:#8aa6c4;">Boylam (Lon)</label>
        <input type="number" step="0.000001" value="${w.lon}" onchange="formWps[${i}].lon=parseFloat(this.value)"/></div>
      <div><label style="font-size:11px;color:#8aa6c4;">Kamera</label>
        <div class="cam-grp">
          <button class="cam-btn on ${w.camera_on?'active':''}" onclick="setCam(${i},true)">Açık</button>
          <button class="cam-btn off ${!w.camera_on?'active':''}" onclick="setCam(${i},false)">Kapalı</button>
        </div>
      </div>`;
    box.appendChild(row);
  });
}

function setCam(i, on) { formWps[i].camera_on = on; renderForm(); }

function fillPreset(mode) {
  let arr = JSON.parse(JSON.stringify(PRESETS));
  if (mode === 'rand') {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    arr.forEach((w, i) => { w.index = i + 1; w.camera_on = Math.random() > 0.45; });
  }
  formWps = arr;
  renderForm();
  document.getElementById('msg').textContent = 'Form dolduruldu — "1. Araca Yükle" butonuna basın.';
}

async function loadPlan() {
  const payload = formWps.map((w, i) => ({index: i+1, label: w.label || ('WP'+(i+1)), lat: w.lat, lon: w.lon, camera_on: w.camera_on}));
  const r = await fetch('/api/load_plan', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message;
}

async function startMission() {
  await loadPlan();
  const r = await fetch('/api/start', {method:'POST'});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message;
}

async function sendEstop() {
  const r = await fetch('/api/estop', {method:'POST'});
  const d = await r.json();
  document.getElementById('msg').textContent = d.message;
}

async function poll() {
  try {
    const r = await fetch('/api/status');
    const s = await r.json();
    const badge = document.getElementById('badge');
    badge.textContent = s.estop ? 'ACİL DURDURMA' : (s.armed ? 'ARM · OTONOM' : 'HAZIR (DISARM)');
    badge.className = 'pill ' + (s.estop ? 'p-no' : (s.armed ? 'p-ok' : 'p-warn'));

    document.getElementById('st-state').textContent = `${s.state || '-'} (WP${s.active_wp || 0})`;
    document.getElementById('st-gps').innerHTML = s.gps_locked
      ? '<span class="pill p-ok">YÜZEY KİLİTLİ</span>'
      : '<span class="pill p-no">SU ALTI · GPS YOK</span>';
    document.getElementById('st-dp').textContent = `${s.depth_m ?? 0} m / ${s.yaw_deg ?? 0}°`;
    document.getElementById('st-sonar').textContent = s.sonar_locked
      ? `KİLİT (${s.sonar_ropes} halat · ${s.dist_to_wp_m} m)`
      : `Ölü Hesap (${s.dist_to_wp_m ?? '-'} m)`;
    const sc = s.score || {};
    document.getElementById('st-time').textContent = `${s.elapsed_s ?? 0}s / ${sc.kalan_sure_s ?? 600}s`;
    document.getElementById('st-score').textContent = `${sc.toplam_puan ?? 0} (${sc.gorev_puani ?? 0}+${sc.sure_puani ?? 0})`;

    const tb = document.getElementById('wp-table');
    tb.innerHTML = (s.waypoints || []).map(w => `
      <tr>
        <td><b>WP${w.index}</b></td>
        <td><span class="pill ${w.camera_on?'p-ok':'p-no'}">${w.camera_on?'AÇIK':'KAPALI'}</span></td>
        <td>${w.reached ? '✅ '+w.arrived_s+'s' : '⏳'}</td>
        <td>${w.photo_taken ? '📸 Çekildi' : (w.camera_on ? '—' : '🚫 Kapalı')}</td>
        <td>${w.gps_reset_done ? '🛰️ Evet' : '—'}</td>
      </tr>`).join('');

    const gal = document.getElementById('gallery');
    const photos = s.photos || [];
    if (photos.length === 0) {
      gal.innerHTML = '<div style="color:var(--muted);font-size:13px;">Henüz fotoğraf çekilmedi.</div>';
    } else {
      gal.innerHTML = photos.map(fn => `
        <div class="photo-card">
          <img src="/photos/${encodeURIComponent(fn)}?t=${Date.now()}" alt="${fn}"/>
          <div class="cap">${fn}</div>
        </div>`).join('');
    }
  } catch (e) {}
}

renderForm();
setInterval(poll, 1000);
poll();
</script>
</body>
</html>
"""


class RefereeUINode(Node):
    def __init__(self):
        super().__init__("referee_ui_node")
        self.declare_parameter("port", 8090)
        self.declare_parameter("photo_dir", "/ros2_ws/gorev1_fotograflar")
        self.declare_parameter("presets_json", "[]")

        self._port = int(self.get_parameter("port").value)
        self._photo_dir = Path(str(self.get_parameter("photo_dir").value)).expanduser()
        self._presets_json = str(self.get_parameter("presets_json").value)
        self._latest_status: dict = {"state": "BEKLEME", "waypoints": []}
        self._lock = threading.Lock()

        self._pub_plan = self.create_publisher(String, "/gorev1/plan_json", 10)
        self.create_subscription(String, "/gorev1/status_json", self._on_status, 10)
        self._cli_arm = self.create_client(SetBool, "/auv/set_armed")
        self._cli_start = self.create_client(Trigger, "/gorev1/start")
        self._cli_estop = self.create_client(Trigger, "/auv/estop")

        self._start_http()
        self.get_logger().info(f"Hakem Kullanıcı Arayüzü hazır: http://127.0.0.1:{self._port}")

    def _on_status(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            with self._lock:
                self._latest_status = data
        except Exception:
            pass

    def _start_http(self) -> None:
        node = self
        html_bytes = HTML_PAGE.replace("__PRESETS_JSON__", self._presets_json).encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def _send_json(self, obj: dict, code: int = 200) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                path = urllib.parse.urlparse(self.path).path
                if path in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(html_bytes)))
                    self.end_headers()
                    self.wfile.write(html_bytes)
                elif path == "/api/status":
                    with node._lock:
                        st = dict(node._latest_status)
                    photos = []
                    if node._photo_dir.exists():
                        photos = sorted(p.name for p in node._photo_dir.glob("wp*.jpg"))
                    st["photos"] = photos
                    self._send_json(st)
                elif path.startswith("/photos/"):
                    fname = Path(urllib.parse.unquote(path[len("/photos/"):])).name
                    fp = node._photo_dir / fname
                    if fp.exists() and fp.suffix.lower() == ".jpg":
                        raw = fp.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)
                    else:
                        self.send_error(404)
                else:
                    self.send_error(404)

            def do_POST(self):
                path = urllib.parse.urlparse(self.path).path
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8") if length > 0 else ""

                if path == "/api/load_plan":
                    try:
                        items = json.loads(body)
                        if not isinstance(items, list) or len(items) != 3:
                            self._send_json({"ok": False, "message": "Tam olarak 3 waypoint gerekli!"}, 400)
                            return
                        # Eski çalışma fotoğraflarını temizle (yeni hakem denemesi temiz başlasın)
                        if node._photo_dir.exists():
                            for old in node._photo_dir.glob("wp*.jpg"):
                                old.unlink(missing_ok=True)
                        node._pub_plan.publish(String(data=json.dumps(items)))
                        self._send_json({"ok": True, "message": "✅ 3 Waypoint ve kamera ayarları araca yüklendi!"})
                    except Exception as exc:
                        self._send_json({"ok": False, "message": f"Hata: {exc}"}, 400)
                elif path == "/api/start":
                    if node._cli_arm.service_is_ready():
                        req = SetBool.Request()
                        req.data = True
                        node._cli_arm.call_async(req)
                    if node._cli_start.service_is_ready():
                        node._cli_start.call_async(Trigger.Request())
                    self._send_json({"ok": True, "message": "🚀 Araç ARM edildi ve Görev 1 başlatıldı!"})
                elif path == "/api/estop":
                    if node._cli_estop.service_is_ready():
                        node._cli_estop.call_async(Trigger.Request())
                    self._send_json({"ok": True, "message": "🛑 ACİL DURDURMA (E-STOP) gönderildi!"})
                else:
                    self.send_error(404)

        self._server = ThreadingHTTPServer(("0.0.0.0", self._port), Handler)
        t = threading.Thread(target=self._server.serve_forever, daemon=True)
        t.start()

    def destroy_node(self):
        try:
            self._server.shutdown()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = RefereeUINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
