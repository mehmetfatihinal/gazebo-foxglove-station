"""TEKNOFEST 2026 Yıldızlar — Görev 2.1 (45 kHz Pingerli Kapı + A/B/C Üçgen Prizma Açılımı) tek doğruluk kaynağı.

Koordinat sistemi: ENU (+X Doğu/İleri, +Y Kuzey/Sol, +Z Yukarı; z=0 su yüzeyi, z=-4.0 m deniz tabanı).
Tümü 100% saf SDF <box> ve <cylinder> ilkellerinden oluşur (harici mesh yok -> OGRE 1.x %100 garanti).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random

from .sea_environment import SeaConfig, sea_config_for_level

SEA_FLOOR_Z = -4.0

# 1. Hedef: Deniz tabanına doğrudan oturan koyu lacivert-petrol kapalı çerçeve + üstte mavi Pinger
# (Şartname Sayfa 17 / kullanıcı referans görseli ile birebir oran ve renkler)
GATE_WIDTH_M = 2.0                 # İç genişlik (Y ekseni)
GATE_HEIGHT_M = 2.2                # İç yükseklik (Z ekseni: -4.0 tabandan -1.8 üst bara)
GATE_BAR_THICK = 0.14
GATE_POS = (7.5, 2.2, SEA_FLOOR_Z + GATE_HEIGHT_M * 0.5)  # (7.5, 2.2, -2.90)
PINGER_POS = (7.5, 2.2, SEA_FLOOR_Z + GATE_HEIGHT_M + GATE_BAR_THICK * 0.5 + 0.21)  # tam üst barın üstünde

# ROV başlangıç konumu ve yönelimi: kapıya BAKILI BAŞLAMAZ! (-2.25 rad ≈ -129° ENU -> kapıya ~145° ters!)
ROV_START_POS = (0.0, 0.0, -0.40)
ROV_START_YAW_RAD = -2.25

# 2. Hedef (Seçmeli 1 — Görev 2.1): Kapının hemen arkasındaki 3 yan yüzlü eşkenar üçgen piramit/prizma
PRISM_POS = (11.6, 2.2, SEA_FLOOR_Z)  # Taban merkezi (z = -4.0 m)
PRISM_BASE_SIDE_M = 1.35              # Eşkenar üçgen taban kenarı
PRISM_HEIGHT_M = 1.15                 # Tepe yüksekliği

# 2. Hedef (Seçmeli 2 — Görev 2.2, Şartname Sayfa 19): Siyah direk üzerinde yeşil dairesel geçiş halkası
# Geçidin tam arkasında değil, daha uzakta ve sağ çaprazda (~7.7 m mesafe, -30° çapraz, 0.95 m daha yukarıda!)
HOOP_POS = (14.2, -1.6, -1.95)        # Geçitten 6.7 m ileri, 3.8 m sağ çapraz ve 0.95 m yukarıda
HOOP_YAW_DEG = -25.0                  # Halka yüzü hafifçe geçit-halka çapraz hattına dönük
HOOP_RADIUS_M = 0.72                  # Merkez yarıçapı (iç net açıklık ~1.34 m)
HOOP_TUBE_THICK = 0.10                # Yeşil halka kesit kalınlığı
HOOP_POLE_RADIUS_M = 0.045            # Deniz tabanına oturan siyah direk yarıçapı

# Renk paleti (SDF ambient/diffuse + OpenCV yüksek kontrast; mavi su/pinger cyanından kesin ayrılır)
FACE_COLORS_RGB: dict[str, tuple[float, float, float]] = {
    "mavi": (0.14, 0.34, 0.98),
    "kirmizi": (0.94, 0.14, 0.14),
    "yesil": (0.14, 0.82, 0.26),
}

# Varsayılan 3 yüz yapılandırması (dış normal yön açıları ENU derece: 180°=-X kapıya bakan, -60°, +60°)
# Rastgele permütasyonla değiştirilebilir: ((normal_yaw_deg, color_name, letter), ...)
DEFAULT_PRISM_FACES: tuple[tuple[float, str, str], ...] = (
    (180.0, "mavi", "A"),
    (-60.0, "kirmizi", "B"),
    (60.0, "yesil", "C"),
)

# Harf stroke tanımları: yerel 2B yüz düzleminde (u: yatay sağa [-0.5..0.5], v: dikey yukarı [-0.5..0.5])
# Her stroke: (u_center, v_center, length_u, width_v, angle_rad)
LETTER_STROKES: dict[str, list[tuple[float, float, float, float, float]]] = {
    "A": [
        (-0.15, 0.0, 0.86, 0.13, math.radians(72.0)),   # sol eğik bacak
        (0.15, 0.0, 0.86, 0.13, math.radians(-72.0)),   # sağ eğik bacak
        (0.0, -0.09, 0.36, 0.12, 0.0),                  # orta yatay çizgi
    ],
    "B": [
        (-0.22, 0.0, 0.13, 0.82, 0.0),    # sol dikey gövde
        (0.00, 0.34, 0.44, 0.13, 0.0),    # üst yatay
        (0.00, 0.00, 0.44, 0.13, 0.0),    # orta yatay
        (0.00, -0.34, 0.44, 0.13, 0.0),   # alt yatay
        (0.20, 0.17, 0.13, 0.34, 0.0),    # üst sağ dikey
        (0.22, -0.17, 0.13, 0.34, 0.0),   # alt sağ dikey
    ],
    "C": [
        (-0.20, 0.0, 0.14, 0.82, 0.0),    # sol dikey gövde
        (0.03, 0.34, 0.48, 0.14, 0.0),    # üst yatay
        (0.03, -0.34, 0.48, 0.14, 0.0),   # alt yatay
    ],
}


def parse_prism_config(spec: str) -> tuple[tuple[float, str, str], ...]:
    """'mavi:A,kirmizi:B,yesil:C' biçimindeki dizgeden 3 yüz tanımı üretir."""
    normals = (180.0, -60.0, 60.0)
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) != 3:
        return DEFAULT_PRISM_FACES
    out = []
    for norm_deg, item in zip(normals, parts):
        col, let = [s.strip() for s in item.split(":")]
        if col not in FACE_COLORS_RGB or let.upper() not in LETTER_STROKES:
            return DEFAULT_PRISM_FACES
        out.append((norm_deg, col, let.upper()))
    return tuple(out)


def _render_pyramid_face_links(faces: tuple[tuple[float, str, str], ...]) -> str:
    """Eşkenar üçgen piramidin 3 eğimli renkli yüzünü ve üzerlerindeki beyaz A/B/C harflerini SDF <link> olarak üretir."""
    # Eşkenar üçgen taban iç teğet çember yarıçapı (merkezden kenar ortasına)
    r_in = PRISM_BASE_SIDE_M / (2.0 * math.sqrt(3.0))
    slant_len = math.hypot(r_in, PRISM_HEIGHT_M)
    # Yüzün dikeyden içe doğru eğim açısı (radyan)
    tilt_from_vert = math.atan2(r_in, PRISM_HEIGHT_M)

    links: list[str] = []
    for fidx, (norm_yaw_deg, color_name, letter) in enumerate(faces):
        r, g, b = FACE_COLORS_RGB[color_name]
        # Link çerçevesi: +X dış normal, +Y yüz boyunca yatay sağa (dışarıdan bakınca sola), +Z yüz boyunca yukarı!
        # Taban kenarının ortası (r_in * cos(yaw), r_in * sin(yaw), 0) noktasında;
        # +Z'nin içe (-X yönüne) yatması için Y ekseni etrafında -tilt_from_vert döndürülür!
        yaw_rad = math.radians(norm_yaw_deg)
        ox = r_in * math.cos(yaw_rad)
        oy = r_in * math.sin(yaw_rad)

        mat_face = (
            f"          <material>"
            f"<ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>"
            f"<diffuse>{min(1.0, r*1.08):.2f} {min(1.0, g*1.08):.2f} {min(1.0, b*1.08):.2f} 1</diffuse>"
            f"<emissive>{r*0.18:.2f} {g*0.18:.2f} {b*0.18:.2f} 1</emissive>"
            f"</material>"
        )
        mat_white = (
            "          <material>"
            "<ambient>0.97 0.98 0.99 1</ambient>"
            "<diffuse>1.0 1.0 1.0 1</diffuse>"
            "<emissive>0.28 0.28 0.28 1</emissive>"
            "</material>"
        )

        lines = [
            f'      <link name="face_{fidx}_{color_name}_{letter}">',
            f"        <pose>{ox:.4f} {oy:.4f} 0.0000 0 {-tilt_from_vert:.4f} {yaw_rad:.4f}</pose>",
        ]
        # 18 kademeli <box> dilimiyle pürüzsüz eşkenar üçgen yüz
        n_strips = 18
        dz = slant_len / n_strips
        for i in range(n_strips):
            frac = (i + 0.5) / n_strips  # 0 taban -> 1 tepe
            width = max(0.025, PRISM_BASE_SIDE_M * (1.0 - frac))
            zc = (i + 0.5) * dz
            lines.append(f'        <visual name="s{i}">')
            lines.append(f"          <pose>0 0 {zc:.4f} 0 0 0</pose>")
            lines.append(f"          <geometry><box><size>0.032 {width:.4f} {dz*1.08:.4f}</size></box></geometry>")
            lines.append(mat_face)
            lines.append("        </visual>")

        # Yüzün tam alt-orta bölgesinde (z = 0.38 * slant_len) yüksek kontrastlı beyaz 3B harf!
        # Dışarıdan yüze bakınca (+X bize bakarken): sağ taraf = +Y, yukarı = +Z, CCW = +roll!
        letter_scale = 0.42
        letter_zc = slant_len * 0.38
        for sidx, (u_c, v_c, lu, lv, ang) in enumerate(LETTER_STROKES[letter]):
            ly = u_c * letter_scale
            lz = letter_zc + v_c * letter_scale
            sy = lu * letter_scale
            sz = lv * letter_scale
            lines.append(f'        <visual name="let_{sidx}">')
            lines.append(f"          <pose>0.026 {ly:.4f} {lz:.4f} {ang:.4f} 0 0</pose>")
            lines.append(f"          <geometry><box><size>0.018 {sy:.4f} {sz:.4f}</size></box></geometry>")
            lines.append(mat_white)
            lines.append("        </visual>")

        lines.append("      </link>")
        links.append("\n".join(lines))
    return "\n".join(links)


def _render_green_hoop_model(
    hoop_pos: tuple[float, float, float] = HOOP_POS,
    hoop_yaw_deg: float = HOOP_YAW_DEG,
    radius_m: float = HOOP_RADIUS_M,
    tube_thick: float = HOOP_TUBE_THICK,
) -> str:
    """Şartname Sayfa 19: Deniz tabanına dik siyah direk üstünde 24 segmentli yeşil dairesel halka (0 mesh)."""
    hx, hy, hz = hoop_pos
    hyaw_rad = math.radians(hoop_yaw_deg)
    n_seg = 24
    seg_len = 2.0 * radius_m * math.sin(math.pi / n_seg) * 1.16
    mat_green = (
        "          <material>"
        "<ambient>0.05 0.72 0.20 1</ambient>"
        "<diffuse>0.06 0.80 0.24 1</diffuse>"
        "<emissive>0.02 0.16 0.05 1</emissive>"
        "</material>"
    )
    mat_pole = (
        "          <material>"
        "<ambient>0.04 0.04 0.045 1</ambient>"
        "<diffuse>0.05 0.05 0.055 1</diffuse>"
        "</material>"
    )
    pole_top = hz - radius_m
    pole_len = max(0.20, pole_top - SEA_FLOOR_Z)
    # Yerel Z: halka merkezi 0, direk halka altından (-radius_m) deniz tabanına iner
    pole_local_z = -(radius_m + pole_len * 0.5)

    lines = [
        '    <!-- 2. HEDEF (Seçmeli 2): Siyah direk üzerinde yeşil dairesel geçiş halkası (30 Puan) -->',
        '    <model name="green_hoop">',
        "      <static>true</static>",
        f"      <pose>{hx:.3f} {hy:.3f} {hz:.3f} 0 0 {hyaw_rad:.4f}</pose>",
        '      <link name="link">',
        '        <visual name="support_pole">',
        f"          <pose>0 0 {pole_local_z:.3f} 0 0 0</pose>",
        f"          <geometry><cylinder><radius>{HOOP_POLE_RADIUS_M:.3f}</radius><length>{pole_len:.3f}</length></cylinder></geometry>",
        mat_pole,
        "        </visual>",
    ]
    for i in range(n_seg):
        theta = 2.0 * math.pi * i / n_seg
        sy = radius_m * math.cos(theta)
        sz = radius_m * math.sin(theta)
        lines.append(f'        <visual name="ring_{i}">')
        lines.append(f"          <pose>0 {sy:.4f} {sz:.4f} {theta:.4f} 0 0</pose>")
        lines.append(f"          <geometry><box><size>{tube_thick:.3f} {tube_thick:.3f} {seg_len:.4f}</size></box></geometry>")
        lines.append(mat_green)
        lines.append("        </visual>")
    lines.extend(["      </link>", "    </model>"])
    return "\n".join(lines)


@dataclass
class Gorev2Course:
    """Görev 2.1 / 2.2 için tek doğruluk kaynağı parkur ve gerçek deniz engelleri yerleşimi."""
    variant: str = "2.1"
    sea_level: str = "calm"
    seed: int = 0
    randomize: bool = False
    sea_cfg: SeaConfig = field(default_factory=SeaConfig)
    rov_start_pos: tuple[float, float, float] = ROV_START_POS
    rov_start_yaw_rad: float = ROV_START_YAW_RAD
    gate_pos: tuple[float, float, float] = GATE_POS
    gate_yaw_deg: float = 0.0
    pinger_pos: tuple[float, float, float] = PINGER_POS
    prism_pos: tuple[float, float, float] = PRISM_POS
    prism_yaw_deg: float = 0.0
    prism_faces: tuple[tuple[float, str, str], ...] = DEFAULT_PRISM_FACES
    hoop_pos: tuple[float, float, float] = HOOP_POS
    hoop_yaw_deg: float = HOOP_YAW_DEG
    # Doğal deniz tabanı öğeleri (Madde 4): (x, y, z, sx, sy, sz, yaw_rad)
    rocks: list[tuple[float, float, float, float, float, float, float]] = field(default_factory=list)
    # Yeşil deniz yosunu öbekleri: (x, y, z_base, height_m, yaw_rad)
    seaweeds: list[tuple[float, float, float, float, float]] = field(default_factory=list)
    # Eğimli kum tepeleri / taban engebesi: (x, y, z, sx, sy, sz, roll, pitch, yaw)
    mounds: list[tuple[float, float, float, float, float, float, float, float, float]] = field(default_factory=list)


def build_gorev2_course(
    variant: str = "2.1",
    sea_level: str = "calm",
    seed: int = 0,
    prism_config: str = "mavi:A,kirmizi:B,yesil:C",
    randomize: bool = False,
) -> Gorev2Course:
    """Seçilen zorluk (`calm` | `realistic` | `harsh`) ve rastgele tohumla 3B deniz parkuru kurar."""
    sea_cfg = sea_config_for_level(sea_level, seed=seed)
    rng = random.Random(seed * 4999 + (22 if variant == "2.2" else 21))

    faces = parse_prism_config(prism_config)
    rov_pos = ROV_START_POS
    rov_yaw = ROV_START_YAW_RAD
    gate_pos = GATE_POS
    gate_yaw_deg = 0.0
    prism_pos = PRISM_POS
    prism_yaw_deg = 0.0
    hoop_pos = HOOP_POS
    hoop_yaw_deg = HOOP_YAW_DEG

    if randomize:
        # 1) Geçit konumu ve hafif yönelimi
        gx = rng.uniform(6.8, 8.8)
        gy = rng.uniform(0.8, 3.6)
        gate_pos = (round(gx, 2), round(gy, 2), SEA_FLOOR_Z + GATE_HEIGHT_M * 0.5)
        gate_yaw_deg = round(rng.uniform(-16.0, 16.0), 1)

        # 2) ROV başlangıç yönelimi: geçitten daima 100°..260° ters (asla geçide bakılı başlamaz!)
        to_gate = math.atan2(gy - rov_pos[1], gx - rov_pos[0])
        offset_rad = math.radians(rng.uniform(100.0, 260.0))
        rov_yaw = round(((to_gate + offset_rad + math.pi) % (2.0 * math.pi)) - math.pi, 3)

        # 3) Geçit çıkış ekseni boyunca 2. hedefleri konumla
        gyaw = math.radians(gate_yaw_deg)
        ex, ey = math.cos(gyaw), math.sin(gyaw)      # geçitten ileri yön
        lx, ly = -ey, ex                              # geçidin solu

        # Görev 2.1: Prizma geçidin ~4.2 m arkasında + rastgele renk×harf dizilimi ve dönüş
        p_fwd = rng.uniform(3.9, 4.7)
        p_lat = rng.uniform(-0.55, 0.55)
        prism_pos = (round(gx + p_fwd * ex + p_lat * lx, 2), round(gy + p_fwd * ey + p_lat * ly, 2), SEA_FLOOR_Z)
        prism_yaw_deg = round(rng.uniform(-35.0, 35.0), 1)
        cols = ["mavi", "kirmizi", "yesil"]
        lets = ["A", "B", "C"]
        rng.shuffle(cols)
        rng.shuffle(lets)
        faces = tuple((norm, c, l) for norm, c, l in zip((180.0, -60.0, 60.0), cols, lets))

        # Görev 2.2: Yeşil halka sol VEYA sağ çaprazda (6.0..8.0 m uzakta, değişken derinlikte!)
        side = rng.choice((-1.0, 1.0))
        h_fwd = rng.uniform(5.6, 7.2)
        h_lat = side * rng.uniform(2.6, 4.0)
        hx = round(gx + h_fwd * ex + h_lat * lx, 2)
        hy = round(gy + h_fwd * ey + h_lat * ly, 2)
        hz = round(-rng.uniform(1.70, 2.45), 2)
        hoop_pos = (hx, hy, hz)
        # Halka yüzü kabaca geçit çıkışına doğru dönük (±8° rastgele eğimle)
        hoop_yaw_deg = round(math.degrees(math.atan2(hy - gy, hx - gx)) + rng.uniform(-8.0, 8.0), 1)

    pinger_pos = (
        gate_pos[0],
        gate_pos[1],
        SEA_FLOOR_Z + GATE_HEIGHT_M + GATE_BAR_THICK * 0.5 + 0.21,
    )

    # Madde 4: Eğimli deniz tabanı tepeleri, koyu kayalar ve yeşil deniz yosunları
    # (Hedeflerin tam iç geçiş koridorunu tıkamadan gerçekçi görsel tuzaklar yerleştirilir)
    clear_pts = [
        (rov_pos[0], rov_pos[1], 1.5),
        (gate_pos[0], gate_pos[1], 2.0),
        (prism_pos[0], prism_pos[1], 2.6) if variant != "2.2" else (hoop_pos[0], hoop_pos[1], 1.8),
    ]

    def _is_clear(x: float, y: float, extra_margin: float = 0.0) -> bool:
        return all(math.hypot(x - cx, y - cy) >= (rad + extra_margin) for cx, cy, rad in clear_pts)

    rocks: list[tuple[float, float, float, float, float, float, float]] = []
    for _ in range(sea_cfg.num_rocks * 3):
        if len(rocks) >= sea_cfg.num_rocks:
            break
        rx = rng.uniform(1.5, 17.5)
        ry = rng.uniform(-5.5, 8.5)
        if not _is_clear(rx, ry, 0.2):
            continue
        sx = rng.uniform(0.35, 0.95)
        sy = rng.uniform(0.35, 0.95)
        sz = rng.uniform(0.22, 0.62)
        rocks.append((round(rx, 2), round(ry, 2), round(SEA_FLOOR_Z + sz * 0.42, 2), round(sx, 2), round(sy, 2), round(sz, 2), round(rng.uniform(0, 3.14), 2)))

    seaweeds: list[tuple[float, float, float, float, float]] = []
    for _ in range(sea_cfg.num_seaweed * 3):
        if len(seaweeds) >= sea_cfg.num_seaweed:
            break
        wx = rng.uniform(2.0, 17.5)
        wy = rng.uniform(-5.5, 8.5)
        if not _is_clear(wx, wy, 0.1):
            continue
        wh = rng.uniform(0.45, 1.05)
        seaweeds.append((round(wx, 2), round(wy, 2), SEA_FLOOR_Z, round(wh, 2), round(rng.uniform(0, 6.28), 2)))

    mounds: list[tuple[float, float, float, float, float, float, float, float, float]] = []
    for _ in range(sea_cfg.seabed_mounds):
        mx = rng.uniform(1.0, 16.5)
        my = rng.uniform(-5.0, 8.0)
        msx = rng.uniform(2.4, 5.2)
        msy = rng.uniform(2.4, 5.2)
        msz = rng.uniform(0.18, 0.36)
        roll = rng.uniform(-0.08, 0.08)
        pitch = rng.uniform(-0.08, 0.08)
        mounds.append((round(mx, 2), round(my, 2), round(SEA_FLOOR_Z - msz * 0.25, 2), round(msx, 2), round(msy, 2), round(msz, 2), round(roll, 3), round(pitch, 3), round(rng.uniform(0, 3.14), 2)))

    return Gorev2Course(
        variant=variant,
        sea_level=sea_cfg.level,
        seed=seed,
        randomize=randomize,
        sea_cfg=sea_cfg,
        rov_start_pos=rov_pos,
        rov_start_yaw_rad=rov_yaw,
        gate_pos=gate_pos,
        gate_yaw_deg=gate_yaw_deg,
        pinger_pos=pinger_pos,
        prism_pos=prism_pos,
        prism_yaw_deg=prism_yaw_deg,
        prism_faces=faces,
        hoop_pos=hoop_pos,
        hoop_yaw_deg=hoop_yaw_deg,
        rocks=rocks,
        seaweeds=seaweeds,
        mounds=mounds,
    )


def _render_sea_clutter_models(course: Gorev2Course) -> str:
    """Eğimli kum tepeleri, koyu deniz kayaları ve yeşil yosun öbeklerini saf SDF ile üretir (0 mesh)."""
    blocks: list[str] = []

    if course.mounds:
        lines = [
            '    <!-- Eğimli/dalgalı deniz tabanı tepeleri (Şartname Sayfa 10 engebeli zemin) -->',
            '    <model name="seabed_mounds">',
            "      <static>true</static>",
            '      <link name="link">',
        ]
        for idx, (mx, my, mz, sx, sy, sz, rr, rp, ry) in enumerate(course.mounds):
            lines.append(f'        <visual name="mound_{idx}">')
            lines.append(f"          <pose>{mx:.2f} {my:.2f} {mz:.2f} {rr:.3f} {rp:.3f} {ry:.2f}</pose>")
            lines.append(f"          <geometry><box><size>{sx:.2f} {sy:.2f} {sz:.2f}</size></box></geometry>")
            lines.append("          <material><ambient>0.22 0.31 0.32 1</ambient><diffuse>0.26 0.36 0.37 1</diffuse></material>")
            lines.append("        </visual>")
        lines.extend(["      </link>", "    </model>"])
        blocks.append("\n".join(lines))

    if course.rocks:
        lines = [
            '    <!-- Koyu deniz kayaları (geçit algılayıcı için gerçekçi doğal görsel tuzak) -->',
            '    <model name="sea_rocks">',
            "      <static>true</static>",
            '      <link name="link">',
        ]
        for idx, (rx, ry, rz, sx, sy, sz, yaw) in enumerate(course.rocks):
            lines.append(f'        <visual name="rock_{idx}">')
            lines.append(f"          <pose>{rx:.2f} {ry:.2f} {rz:.2f} 0.08 -0.06 {yaw:.2f}</pose>")
            lines.append(f"          <geometry><box><size>{sx:.2f} {sy:.2f} {sz:.2f}</size></box></geometry>")
            lines.append("          <material><ambient>0.06 0.11 0.14 1</ambient><diffuse>0.09 0.15 0.18 1</diffuse></material>")
            lines.append("        </visual>")
        lines.extend(["      </link>", "    </model>"])
        blocks.append("\n".join(lines))

    if course.seaweeds:
        lines = [
            '    <!-- Yeşil deniz yosunları (yeşil halka ve yeşil prizma için gerçekçi doğal tuzak) -->',
            '    <model name="sea_kelp">',
            "      <static>true</static>",
            '      <link name="link">',
        ]
        for idx, (wx, wy, wz, wh, yaw) in enumerate(course.seaweeds):
            # Her öbek 3 eğimli yeşil yapraktan oluşur
            for bidx, (dx, dy, tilt) in enumerate(((0.0, 0.0, 0.14), (0.09, 0.06, -0.18), (-0.08, 0.07, 0.22))):
                lines.append(f'        <visual name="kelp_{idx}_{bidx}">')
                lines.append(f"          <pose>{wx + dx:.2f} {wy + dy:.2f} {wz + wh * 0.5:.2f} {tilt:.2f} 0.08 {yaw + bidx * 1.1:.2f}</pose>")
                lines.append(f"          <geometry><box><size>0.04 0.12 {wh:.2f}</size></box></geometry>")
                lines.append("          <material><ambient>0.06 0.42 0.14 1</ambient><diffuse>0.08 0.50 0.16 1</diffuse></material>")
                lines.append("        </visual>")
        lines.extend(["      </link>", "    </model>"])
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def generate_gorev2_sdf(
    faces: tuple[tuple[float, str, str], ...] = DEFAULT_PRISM_FACES,
    variant: str = "2.1",
    sea_level: str = "calm",
    seed: int = 0,
    randomize: bool = False,
    course: Gorev2Course | None = None,
) -> str:
    """TEKNOFEST 2026 Yıldızlar Görev 2.1 (Prizma) veya 2.2 (Yeşil Dairesel Halka) 3B deniz dünyası üretir."""
    if course is None:
        cfg_str = ",".join(f"{c}:{l}" for _, c, l in faces)
        course = build_gorev2_course(
            variant=variant,
            sea_level=sea_level,
            seed=seed,
            prism_config=cfg_str,
            randomize=randomize,
        )

    gx, gy, gz = course.gate_pos
    gyaw_rad = math.radians(course.gate_yaw_deg)
    prx, pry, prz = course.prism_pos
    pryaw_rad = math.radians(course.prism_yaw_deg)
    hw = GATE_WIDTH_M * 0.5
    hh = GATE_HEIGHT_M * 0.5
    bt = GATE_BAR_THICK
    pinger_local_z = hh + bt * 0.5 + 0.21

    # Kapı doğrudan deniz tabanına (z = -4.0 m) oturan kapalı dikdörtgen çerçevedir (ayak yok!)
    if course.variant == "2.2":
        second_target_xml = _render_green_hoop_model(
            hoop_pos=course.hoop_pos,
            hoop_yaw_deg=course.hoop_yaw_deg,
        )
        world_name = "yildizlar_gorev2_2"
    else:
        pyramid_links = _render_pyramid_face_links(course.prism_faces)
        second_target_xml = (
            '    <!-- 2. HEDEF: Eşkenar Üçgen Prizma / Piramit Bulmacası (A, B, C — 60 Puan) -->\n'
            '    <model name="abc_prism">\n'
            "      <static>true</static>\n"
            f"      <pose>{prx:.3f} {pry:.3f} {prz:.3f} 0 0 {pryaw_rad:.4f}</pose>\n"
            f"{pyramid_links}\n"
            "    </model>"
        )
        world_name = "yildizlar_gorev2"

    clutter_xml = _render_sea_clutter_models(course)
    if course.sea_cfg.fog_density > 0.0:
        bg_rgba = "0.11 0.36 0.42 1" if course.sea_level == "harsh" else "0.14 0.42 0.50 1"
        fog_xml = (
            f"\n      <fog>"
            f"<color>{bg_rgba}</color>"
            f"<type>exp</type>"
            f"<density>{course.sea_cfg.fog_density:.3f}</density>"
            f"<start>{course.sea_cfg.fog_start_m:.1f}</start>"
            f"<end>{course.sea_cfg.fog_end_m:.1f}</end>"
            f"</fog>"
        )
        ambient_rgba = "0.62 0.72 0.76 1" if course.sea_level == "harsh" else "0.66 0.75 0.80 1"
    else:
        bg_rgba = "0.18 0.50 0.64 1"
        fog_xml = ""
        ambient_rgba = "0.72 0.78 0.84 1"

    return f"""<?xml version="1.0"?>
<sdf version="1.8">
  <world name="{world_name}">
    <physics name="1ms" type="ignored">
      <max_step_size>0.01</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>

    <plugin filename="libignition-gazebo-physics-system.so"
            name="ignition::gazebo::systems::Physics"/>
    <plugin filename="libignition-gazebo-user-commands-system.so"
            name="ignition::gazebo::systems::UserCommands"/>
    <plugin filename="libignition-gazebo-scene-broadcaster-system.so"
            name="ignition::gazebo::systems::SceneBroadcaster"/>
    <plugin filename="libignition-gazebo-buoyancy-system.so"
            name="ignition::gazebo::systems::Buoyancy">
      <uniform_fluid_density>1000</uniform_fluid_density>
    </plugin>
    <plugin filename="libignition-gazebo-sensors-system.so"
            name="ignition::gazebo::systems::Sensors">
      <render_engine>ogre</render_engine>
    </plugin>
    <plugin filename="libignition-gazebo-imu-system.so"
            name="ignition::gazebo::systems::Imu"/>

    <scene>
      <ambient>{ambient_rgba}</ambient>
      <background>{bg_rgba}</background>{fog_xml}
      <shadows>false</shadows>
    </scene>

    <light type="directional" name="sea_sun">
      <cast_shadows>false</cast_shadows>
      <pose>8 2 10 0 0 0</pose>
      <diffuse>0.94 0.97 1.0 1</diffuse>
      <specular>0.2 0.25 0.3 1</specular>
      <direction>-0.15 0.08 -0.98</direction>
    </light>

    <!-- Deniz tabanı (40m x 30m, z = -4.0 m, doğal kum-petrol kontrastı; hiçbir maskeyle karışmaz) -->
    <model name="seabed">
      <static>true</static>
      <pose>8.0 2.0 -4.10 0 0 0</pose>
      <link name="link">
        <collision name="col"><geometry><box><size>40.0 30.0 0.20</size></box></geometry></collision>
        <visual name="vis">
          <geometry><box><size>40.0 30.0 0.20</size></box></geometry>
          <material><ambient>0.24 0.34 0.36 1</ambient><diffuse>0.28 0.38 0.40 1</diffuse></material>
        </visual>
      </link>
    </model>

{clutter_xml}

    <!-- 1. HEDEF: Deniz tabanına oturan koyu lacivert-petrol kapalı çerçeve + üstte mavi 45 kHz Pinger -->
    <model name="pinger_gate">
      <static>true</static>
      <pose>{gx:.3f} {gy:.3f} {gz:.3f} 0 0 {gyaw_rad:.4f}</pose>
      <link name="link">
        <!-- Sol dikey çerçeve -->
        <visual name="left_post">
          <pose>0 {hw:.3f} 0 0 0 0</pose>
          <geometry><box><size>{bt:.3f} {bt:.3f} {GATE_HEIGHT_M + bt:.3f}</size></box></geometry>
          <material><ambient>0.03 0.16 0.23 1</ambient><diffuse>0.04 0.20 0.28 1</diffuse></material>
        </visual>
        <!-- Sağ dikey çerçeve -->
        <visual name="right_post">
          <pose>0 {-hw:.3f} 0 0 0 0</pose>
          <geometry><box><size>{bt:.3f} {bt:.3f} {GATE_HEIGHT_M + bt:.3f}</size></box></geometry>
          <material><ambient>0.03 0.16 0.23 1</ambient><diffuse>0.04 0.20 0.28 1</diffuse></material>
        </visual>
        <!-- Üst yatay bar -->
        <visual name="top_bar">
          <pose>0 0 {hh:.3f} 0 0 0</pose>
          <geometry><box><size>{bt:.3f} {GATE_WIDTH_M + bt:.3f} {bt:.3f}</size></box></geometry>
          <material><ambient>0.03 0.16 0.23 1</ambient><diffuse>0.04 0.20 0.28 1</diffuse></material>
        </visual>
        <!-- Alt yatay bar (doğrudan deniz tabanında) -->
        <visual name="bottom_bar">
          <pose>0 0 {-hh + bt * 0.5:.3f} 0 0 0</pose>
          <geometry><box><size>{bt:.3f} {GATE_WIDTH_M + bt:.3f} {bt:.3f}</size></box></geometry>
          <material><ambient>0.03 0.16 0.23 1</ambient><diffuse>0.04 0.20 0.28 1</diffuse></material>
        </visual>
        <!-- ULB-362C/45 Pinger silindiri (üst barın tam ortasında parlak mavi/camgöbeği) -->
        <visual name="pinger_unit">
          <pose>0 0 {pinger_local_z:.3f} 0 0 0</pose>
          <geometry><cylinder><radius>0.11</radius><length>0.42</length></cylinder></geometry>
          <material><ambient>0.04 0.56 0.80 1</ambient><diffuse>0.06 0.62 0.88 1</diffuse><emissive>0.02 0.14 0.22 1</emissive></material>
        </visual>
      </link>
    </model>

{second_target_xml}

    <!-- MERGENIYE BÜYÜK ROV: Kapıya bakılı başlamaz -> önce 45 kHz pingerle dönüp hedefi bulur -->
    <model name="mergeniye_rov">
      <pose>{course.rov_start_pos[0]:.2f} {course.rov_start_pos[1]:.2f} {course.rov_start_pos[2]:.2f} 0 0 {course.rov_start_yaw_rad:.3f}</pose>
      <link name="base_link">
        <inertial>
          <mass>95.04</mass>
          <inertia>
            <ixx>2.8</ixx><ixy>0</ixy><ixz>0</ixz>
            <iyy>4.2</iyy><iyz>0</iyz>
            <izz>4.6</izz>
          </inertia>
        </inertial>

        <collision name="hull_collision">
          <geometry><box><size>0.60 0.44 0.36</size></box></geometry>
        </collision>

        <visual name="hull_visual">
          <geometry><box><size>0.36 0.26 0.20</size></box></geometry>
          <material>
            <ambient>0.10 0.14 0.20 1</ambient>
            <diffuse>0.15 0.22 0.32 1</diffuse>
          </material>
        </visual>

        <sensor name="bottom_camera" type="camera">
          <pose>0.220 0.0 -0.146 0 1.0472 0</pose>
          <always_on>true</always_on>
          <update_rate>8</update_rate>
          <topic>/mergeniye_rov/bottom_camera/image</topic>
          <camera>
            <horizontal_fov>1.0472</horizontal_fov>
            <image><width>640</width><height>360</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>30.0</far></clip>
          </camera>
        </sensor>

        <!-- Ön Kamera: Kapı hizalama ve Prizma A/B/C okuma için ana göz -->
        <sensor name="front_camera" type="camera">
          <pose>0.304 -0.013 0.144 0 0.08 0</pose>
          <always_on>true</always_on>
          <update_rate>10</update_rate>
          <topic>/mergeniye_rov/front_camera/image</topic>
          <camera>
            <horizontal_fov>1.22</horizontal_fov>
            <image><width>640</width><height>360</height><format>R8G8B8</format></image>
            <clip><near>0.05</near><far>35.0</far></clip>
          </camera>
        </sensor>

        <sensor name="imu_sensor" type="imu">
          <pose>0.159 -0.003 -0.017 0 0 0</pose>
          <always_on>true</always_on>
          <update_rate>50</update_rate>
          <topic>/mergeniye_rov/imu</topic>
        </sensor>
      </link>

      <plugin filename="libignition-gazebo-hydrodynamics-system.so"
              name="ignition::gazebo::systems::Hydrodynamics">
        <link_name>base_link</link_name>
        <xDotU>-4.8</xDotU><yDotV>-8.0</yDotV><zDotW>-10.0</zDotW>
        <kDotP>-0.5</kDotP><mDotQ>-0.8</mDotQ><nDotR>-0.8</nDotR>
        <xUabsU>-35.0</xUabsU><xU>-12.0</xU>
        <yVabsV>-55.0</yVabsV><yV>-18.0</yV>
        <zWabsW>-65.0</zWabsW><zW>-20.0</zW>
        <kPabsP>-4.0</kPabsP><kP>-2.5</kP>
        <mQabsQ>-4.0</mQabsQ><mQ>-2.5</mQ>
        <nRabsR>-5.0</nRabsR><nR>-3.0</nR>
      </plugin>

      <plugin filename="libignition-gazebo-velocity-control-system.so"
              name="ignition::gazebo::systems::VelocityControl">
        <topic>/model/mergeniye_rov/cmd_vel</topic>
      </plugin>

      <plugin filename="libignition-gazebo-odometry-publisher-system.so"
              name="ignition::gazebo::systems::OdometryPublisher">
        <odom_frame>odom</odom_frame>
        <robot_base_frame>base_link</robot_base_frame>
        <odom_publish_frequency>30</odom_publish_frequency>
        <odom_topic>/model/mergeniye_rov/odometry</odom_topic>
        <dimensions>3</dimensions>
      </plugin>
    </model>
  </world>
</sdf>
"""
