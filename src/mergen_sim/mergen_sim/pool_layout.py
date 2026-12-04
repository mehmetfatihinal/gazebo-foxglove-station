"""TEKNOFEST sanal havuz dünyasının tek doğruluk kaynağı (koordinat, boyut ve anomali şekilleri).

Gazebo SDF dünyası (`worlds/teknofest_pool.sdf`), STL anomali ağları (`meshes/anomalies/*.stl`)
ve Foxglove 3B sahne işaretçileri (`/sim/world_markers`) birebir aynı geometriyi kullanır.
Koordinat sistemi: ENU, z=0 su yüzeyi, z=-2.5 m havuz tabanı.
"""

from __future__ import annotations

import math
from pathlib import Path

POOL_FLOOR_Z = -2.5

# 5 köşeli (6 bacaklı) zorlaştırılmış kırmızı-siyah şerit parkuru:
#   Bacak 1 (+X): (0.0,  0.0) -> (3.0,  0.0)   [Köşe 1: SAĞ  (+1)]
#   Bacak 2 (-Y): (3.0,  0.0) -> (3.0, -3.0)   [Köşe 2: SOL  (-1)]
#   Bacak 3 (+X): (3.0, -3.0) -> (6.2, -3.0)   [Köşe 3: SOL  (-1)]
#   Bacak 4 (+Y): (6.2, -3.0) -> (6.2, +0.4)   [Köşe 4: SAĞ  (+1)]
#   Bacak 5 (+X): (6.2, +0.4) -> (9.4, +0.4)   [Köşe 5: SAĞ  (+1)]
#   Bacak 6 (-Y): (9.4, +0.4) -> (9.4, -2.8)   [Bitiş]
TRACK_CORNER_COUNT = 5
TRACK_CORNER_DIRS = (1, -1, -1, 1, 1)

# (isim, tip, (x, y, z), (sx, sy, sz), (r, g, b, a))
# tip: "box" | "cylinder" | "sphere"
WORLD_OBJECTS: list[
    tuple[str, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float]]
] = [
    # Havuz tabanı (22m x 14m, x in [-6, 16], y in [-7, 7])
    ("pool_floor", "box", (5.0, 0.0, -2.55), (22.0, 14.0, 0.10), (0.35, 0.65, 0.85, 0.55)),

    # 1) Zorlaştırılmış 5 köşeli (6 bacaklı) kırmızı-siyah şerit parkuru
    # Not: z=-2.493 (kırmızı) ve z=-2.488 (siyah) -> fayans katmanının (-2.498) tam üstünde
    # Bacak 1 (+X): (0.0, 0.0) -> (3.0, 0.0)
    ("rb_leg1_red", "box", (1.50, 0.0, -2.493), (3.15, 0.15, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg1_blk", "box", (1.50, 0.0, -2.488), (3.03, 0.03, 0.01), (0.05, 0.05, 0.05, 1.0)),
    # Bacak 2 (-Y): (3.0, 0.0) -> (3.0, -3.0)
    ("rb_leg2_red", "box", (3.00, -1.50, -2.493), (0.15, 3.15, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg2_blk", "box", (3.00, -1.50, -2.488), (0.03, 3.03, 0.01), (0.05, 0.05, 0.05, 1.0)),
    # Bacak 3 (+X): (3.0, -3.0) -> (6.2, -3.0)
    ("rb_leg3_red", "box", (4.60, -3.00, -2.493), (3.35, 0.15, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg3_blk", "box", (4.60, -3.00, -2.488), (3.23, 0.03, 0.01), (0.05, 0.05, 0.05, 1.0)),
    # Bacak 4 (+Y): (6.2, -3.0) -> (6.2, +0.4)
    ("rb_leg4_red", "box", (6.20, -1.30, -2.493), (0.15, 3.55, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg4_blk", "box", (6.20, -1.30, -2.488), (0.03, 3.43, 0.01), (0.05, 0.05, 0.05, 1.0)),
    # Bacak 5 (+X): (6.2, +0.4) -> (9.4, +0.4)
    ("rb_leg5_red", "box", (7.80, 0.40, -2.493), (3.35, 0.15, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg5_blk", "box", (7.80, 0.40, -2.488), (3.23, 0.03, 0.01), (0.05, 0.05, 0.05, 1.0)),
    # Bacak 6 (-Y): (9.4, +0.4) -> (9.4, -2.8)
    ("rb_leg6_red", "box", (9.40, -1.20, -2.493), (0.15, 3.35, 0.01), (0.88, 0.12, 0.12, 1.0)),
    ("rb_leg6_blk", "box", (9.40, -1.20, -2.488), (0.03, 3.23, 0.01), (0.05, 0.05, 0.05, 1.0)),

    # 2) Siyah kulvar şeridi (y = +4.2 m, kırmızı-siyah parkurdan tamamen ayrı)
    ("dark_lane_main", "box", (4.5, 4.2, -2.493), (9.0, 0.20, 0.01), (0.06, 0.06, 0.08, 1.0)),

    # 3) Su altı geçiş kapısı (Gate) x = 11.8 m, y = 0.4 m
    ("gate_left_post", "cylinder", (11.8, 1.6, -1.5), (0.08, 0.08, 2.0), (0.96, 0.45, 0.08, 1.0)),
    ("gate_right_post", "cylinder", (11.8, -0.8, -1.5), (0.08, 0.08, 2.0), (0.96, 0.45, 0.08, 1.0)),
    ("gate_top_bar", "box", (11.8, 0.4, -0.55), (0.08, 2.48, 0.08), (0.96, 0.45, 0.08, 1.0)),

    # 4) Dönme şamandırası + Bitiş karesi (5 halatlı şamandıra)
    ("orbit_buoy_rope", "cylinder", (13.8, 0.4, -1.55), (0.03, 0.03, 1.9), (0.90, 0.90, 0.90, 0.9)),
    ("orbit_buoy_ball", "sphere", (13.8, 0.4, -0.55), (0.34, 0.34, 0.34), (0.95, 0.18, 0.15, 1.0)),

    ("finish_c1", "sphere", (12.5, 3.2, -0.60), (0.28, 0.28, 0.28), (0.98, 0.78, 0.10, 1.0)),
    ("finish_c2", "sphere", (14.5, 3.2, -0.60), (0.28, 0.28, 0.28), (0.98, 0.78, 0.10, 1.0)),
    ("finish_c3", "sphere", (12.5, 5.2, -0.60), (0.28, 0.28, 0.28), (0.98, 0.78, 0.10, 1.0)),
    ("finish_c4", "sphere", (14.5, 5.2, -0.60), (0.28, 0.28, 0.28), (0.98, 0.78, 0.10, 1.0)),
    ("finish_mid", "sphere", (13.5, 4.2, -0.60), (0.32, 0.32, 0.32), (0.15, 0.88, 0.35, 1.0)),
]

# Sarı anomali şekilleri (yolov8n_trained.pt sınıflarıyla birebir eşleşir):
# (model_adi, sekil_tipi, (x, y, z), yaricap_m, kalinlik_m, yaw_rad, (r, g, b, a))
# Kırmızı-siyah parkurun her bacağının tam ortasında, şeridin doğrudan ÜZERİNDE (z=-2.478 -> şerit üstü -2.485)
ANOMALY_OBJECTS: list[
    tuple[str, str, tuple[float, float, float], float, float, float, tuple[float, float, float, float]]
] = [
    # Kırmızı-siyah 5 köşeli parkur boyunca şeridin üzerinde 6 farklı sarı anomali
    ("anomaly_leg1_yildiz", "yildiz", (1.50, 0.00, -2.476), 0.22, 0.014, -math.pi / 2.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_leg2_yonca", "yonca", (3.00, -1.50, -2.476), 0.22, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_leg3_kare", "kare", (4.60, -3.00, -2.476), 0.22, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_leg4_ucgen", "ucgen", (6.20, -1.30, -2.476), 0.22, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_leg5_daire", "daire", (7.80, 0.40, -2.476), 0.22, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_leg6_altigen", "altigen", (9.40, -1.20, -2.476), 0.21, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    # Siyah kulvar şeridi (y = +4.2 m) üzerindeki sarı hedefler
    ("anomaly_dark_kare", "kare", (2.20, 4.20, -2.476), 0.22, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_dark_yildiz", "yildiz", (5.00, 4.20, -2.476), 0.24, 0.014, -math.pi / 2.0, (0.98, 0.90, 0.06, 1.0)),
    ("anomaly_dark_yonca", "yonca", (7.60, 4.20, -2.476), 0.24, 0.014, 0.0, (0.98, 0.90, 0.06, 1.0)),
]

# Gerçek test havuzunu taklit eden lacivert fayans katmanı (z = -2.499, h = 0.002 -> üst yüzey -2.498)
# 1) Yüzme havuzu koyu lacivert kulvar fayans bantları (parkuru enine/boyuna kesen zorlayıcı çizgiler)
POOL_NAVY_BANDS: list[
    tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float]]
] = [
    ("navy_lane_x1", (2.10, -1.50, -2.4988), (0.24, 5.40, 0.002), (0.04, 0.09, 0.26, 1.0)),
    ("navy_lane_x2", (5.10, -1.50, -2.4988), (0.24, 5.40, 0.002), (0.04, 0.09, 0.26, 1.0)),
    ("navy_lane_x3", (8.10, -1.50, -2.4988), (0.24, 5.40, 0.002), (0.04, 0.09, 0.26, 1.0)),
    ("navy_lane_y1", (4.80, -0.60, -2.4988), (10.80, 0.22, 0.002), (0.05, 0.11, 0.30, 1.0)),
    ("navy_lane_y2", (4.80, -2.40, -2.4988), (10.80, 0.22, 0.002), (0.05, 0.11, 0.30, 1.0)),
]

TILE_PITCH_M = 0.30
TILE_SIZE_M = 0.282


def build_navy_mosaic_tiles() -> list[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
    """Havuz tabanında 30x30 cm fayans ızgarasında deterministik lacivert & koyu mavi mozaik karolar üretir."""
    tiles: list[tuple[tuple[float, float, float], tuple[float, float, float, float]]] = []
    # x in [-0.6, 10.5], y in [-3.9, 1.5]
    for ix in range(-2, 36):
        for iy in range(-13, 6):
            # Deterministik karma (gerçek havuzdaki karışık lacivert/koyu mavi mozaik fayans dağılımı)
            h = ((ix * 73856093) ^ (iy * 19349663) ^ 0x5A3C) & 0xFF
            x = ix * TILE_PITCH_M
            y = iy * TILE_PITCH_M
            if h < 42:
                # Çok koyu lacivert fayans (siyahla en kolay karışan ton)
                tiles.append(((x, y, -2.4990), (0.03, 0.08, 0.24, 1.0)))
            elif h < 88:
                # Klasik havuz laciverti fayans
                tiles.append(((x, y, -2.4990), (0.06, 0.14, 0.38, 1.0)))
            elif h < 130:
                # Orta-koyu kobalt mavi fayans (gerçekçi mozaik geçişi)
                tiles.append(((x, y, -2.4990), (0.12, 0.28, 0.54, 1.0)))
    return tiles


POOL_NAVY_TILES = build_navy_mosaic_tiles()


def render_pool_navy_tiles_sdf_block() -> str:
    """Havuz tabanı derz çizgileri + lacivert fayans mozaikleri + lacivert havuz kulvar bantlarını SDF olarak üretir."""
    lines = [
        '    <model name="pool_navy_tiles">',
        "      <static>true</static>",
        "      <pose>0 0 0 0 0 0</pose>",
        '      <link name="link">',
    ]
    vid = 0
    # 1) Açık renk fayans derz ızgarası (30 cm aralıklı)
    grout_mat = (
        "          <material>"
        "<ambient>0.68 0.84 0.92 1</ambient>"
        "<diffuse>0.72 0.88 0.96 1</diffuse>"
        "</material>"
    )
    for ix in range(-2, 37):
        gx = ix * TILE_PITCH_M - TILE_PITCH_M * 0.5
        lines.append(f'        <visual name="gx{vid}">')
        lines.append(f"          <pose>{gx:.3f} -1.200 -2.4995 0 0 0</pose>")
        lines.append("          <geometry><box><size>0.014 6.000 0.001</size></box></geometry>")
        lines.append(grout_mat)
        lines.append("        </visual>")
        vid += 1
    for iy in range(-13, 7):
        gy = iy * TILE_PITCH_M - TILE_PITCH_M * 0.5
        lines.append(f'        <visual name="gy{vid}">')
        lines.append(f"          <pose>4.950 {gy:.3f} -2.4995 0 0 0</pose>")
        lines.append("          <geometry><box><size>11.700 0.014 0.001</size></box></geometry>")
        lines.append(grout_mat)
        lines.append("        </visual>")
        vid += 1

    # 2) Lacivert / koyu mavi mozaik fayanslar
    for (tx, ty, tz), (r, g, b, a) in POOL_NAVY_TILES:
        lines.append(f'        <visual name="t{vid}">')
        lines.append(f"          <pose>{tx:.3f} {ty:.3f} {tz:.4f} 0 0 0</pose>")
        lines.append(
            f"          <geometry><box><size>{TILE_SIZE_M:.3f} {TILE_SIZE_M:.3f} 0.002</size></box></geometry>"
        )
        lines.append(
            f"          <material><ambient>{r:.2f} {g:.2f} {b:.2f} {a:.1f}</ambient>"
            f"<diffuse>{r*1.15:.2f} {g*1.15:.2f} {b*1.15:.2f} {a:.1f}</diffuse></material>"
        )
        lines.append("        </visual>")
        vid += 1

    # 3) Koyu lacivert havuz kulvar fayans bantları
    for bname, (bx, by, bz), (sx, sy, sz), (r, g, b, a) in POOL_NAVY_BANDS:
        lines.append(f'        <visual name="{bname}">')
        lines.append(f"          <pose>{bx:.3f} {by:.3f} {bz:.4f} 0 0 0</pose>")
        lines.append(f"          <geometry><box><size>{sx:.3f} {sy:.3f} {sz:.4f}</size></box></geometry>")
        lines.append(
            f"          <material><ambient>{r:.2f} {g:.2f} {b:.2f} {a:.1f}</ambient>"
            f"<diffuse>{r*1.15:.2f} {g*1.15:.2f} {b*1.15:.2f} {a:.1f}</diffuse></material>"
        )
        lines.append("        </visual>")

    lines.append("      </link>")
    lines.append("    </model>")
    return "\n".join(lines)

ANOMALY_SHAPES = ("yildiz", "yonca", "kare", "ucgen", "daire", "altigen")


def anomaly_sdf_primitives(shape: str, radius: float = 0.22) -> list[tuple]:
    """Harici mesh gerektirmeden saf SDF box/cylinder ilkelleriyle 3B anomali şekli üretir.

    Döndürülen öğeler:
      ("box", x, y, sx, sy, yaw_rad)
      ("cyl", x, y, r)
    """
    prims: list[tuple] = []
    if shape == "kare":
        s = radius * 1.70
        prims.append(("box", 0.0, 0.0, s, s, 0.0))
    elif shape == "daire":
        prims.append(("cyl", 0.0, 0.0, radius))
    elif shape == "yonca":
        d = radius * 0.45
        lr = radius * 0.52
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                prims.append(("cyl", sx * d, sy * d, lr))
        prims.append(("cyl", 0.0, 0.0, radius * 0.42))
    elif shape == "altigen":
        w = radius * 1.0
        length = radius * math.sqrt(3.0)
        for deg in (0.0, 60.0, 120.0):
            prims.append(("box", 0.0, 0.0, length, w, math.radians(deg)))
    elif shape == "ucgen":
        h = radius * 1.65
        base = h * 2.0 / math.sqrt(3.0)
        n = 18
        dy = h / n
        y_bot = -h * 0.40
        for i in range(n):
            frac = (i + 0.5) / n
            w = max(0.012, base * (1.0 - frac))
            yc = y_bot + (i + 0.5) * dy
            prims.append(("box", 0.0, yc, w, dy * 1.05, 0.0))
    elif shape == "yildiz":
        r_in = radius * 0.42
        prims.append(("cyl", 0.0, 0.0, r_in * 0.96))
        ray_len = radius - r_in * 0.72
        base_w = 2.0 * r_in * math.sin(math.radians(36.0)) * 1.08
        n = 8
        ds = ray_len / n
        for k in range(5):
            ang = math.radians(90.0 + k * 72.0)
            ca, sa = math.cos(ang), math.sin(ang)
            for i in range(n):
                frac = (i + 0.5) / n
                w = max(0.010, base_w * (1.0 - frac))
                dist = r_in * 0.72 + (i + 0.5) * ds
                prims.append(("box", dist * ca, dist * sa, ds * 1.10, w, ang))
    else:
        raise ValueError(f"Bilinmeyen anomali şekli: {shape!r}")
    return prims


def render_anomaly_sdf_block(model_name: str, shape: str, pos, radius: float, thickness: float, yaw: float) -> str:
    """Tek bir anomali modeli için saf SDF <model> XML bloğu üretir (OGRE 1.x %100 uyumlu)."""
    lines = [
        f'    <model name="{model_name}">',
        "      <static>true</static>",
        f"      <pose>{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.4f} 0 0 {yaw:.4f}</pose>",
        '      <link name="link">',
    ]
    mat = (
        "          <material>"
        "<ambient>0.98 0.90 0.06 1</ambient>"
        "<diffuse>1.0 0.92 0.06 1</diffuse>"
        "<emissive>0.25 0.22 0.02 1</emissive>"
        "</material>"
    )
    for idx, p in enumerate(anomaly_sdf_primitives(shape, radius)):
        # Mikroskopik z-ofseti (0.05 mm) ile OGRE 1.x eşdüzlem çakışmasını sıfırlar
        dz = idx * 0.00005
        lines.append(f'        <visual name="v{idx}">')
        if p[0] == "cyl":
            _, x, y, r = p
            lines.append(f"          <pose>{x:.4f} {y:.4f} {dz:.5f} 0 0 0</pose>")
            lines.append(
                f"          <geometry><cylinder><radius>{r:.4f}</radius><length>{thickness:.4f}</length></cylinder></geometry>"
            )
        else:
            _, x, y, sx, sy, pyaw = p
            lines.append(f"          <pose>{x:.4f} {y:.4f} {dz:.5f} 0 0 {pyaw:.4f}</pose>")
            lines.append(
                f"          <geometry><box><size>{sx:.4f} {sy:.4f} {thickness:.4f}</size></box></geometry>"
            )
        lines.append(mat)
        lines.append("        </visual>")
    lines.append("      </link>")
    lines.append("    </model>")
    return "\n".join(lines)


def shape_polygon_2d(shape: str, radius: float = 0.22) -> list[tuple[float, float]]:
    """Verilen anomali şekli için saat yönünün tersine (CCW) 2B köşe listesi döndürür."""
    pts: list[tuple[float, float]] = []
    if shape == "yildiz":
        for i in range(10):
            ang = math.radians(90.0 + i * 36.0)
            rad = radius if i % 2 == 0 else radius * 0.42
            pts.append((rad * math.cos(ang), rad * math.sin(ang)))
    elif shape == "yonca":
        n = 48
        for i in range(n):
            th = 2.0 * math.pi * i / n
            rad = radius * (0.45 + 0.55 * abs(math.sin(2.0 * th)))
            pts.append((rad * math.cos(th), rad * math.sin(th)))
    elif shape == "kare":
        s = radius * 0.85
        pts = [(-s, -s), (s, -s), (s, s), (-s, s)]
    elif shape == "ucgen":
        for i in range(3):
            ang = math.radians(90.0 + i * 120.0)
            pts.append((radius * math.cos(ang), radius * math.sin(ang)))
    elif shape == "daire":
        n = 32
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            pts.append((radius * math.cos(ang), radius * math.sin(ang)))
    elif shape == "altigen":
        for i in range(6):
            ang = math.radians(i * 60.0)
            pts.append((radius * math.cos(ang), radius * math.sin(ang)))
    else:
        raise ValueError(f"Bilinmeyen anomali şekli: {shape!r}")
    return pts


def extrude_polygon_triangles(
    pts_2d: list[tuple[float, float]], height: float = 0.015
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]]:
    """2B yıldız-şekilli (star-shaped) çokgeni z in [-h/2, +h/2] aralığında 3B üçgenlere dönüştürür."""
    hz = height * 0.5
    n = len(pts_2d)
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    top_c = (0.0, 0.0, hz)
    bot_c = (0.0, 0.0, -hz)
    for i in range(n):
        x0, y0 = pts_2d[i]
        x1, y1 = pts_2d[(i + 1) % n]
        # Üst kapak (+Z normal)
        tris.append((top_c, (x0, y0, hz), (x1, y1, hz)))
        # Alt kapak (-Z normal)
        tris.append((bot_c, (x1, y1, -hz), (x0, y0, -hz)))
        # Yan duvar (2 üçgen)
        tris.append(((x0, y0, -hz), (x1, y1, -hz), (x1, y1, hz)))
        tris.append(((x0, y0, -hz), (x1, y1, hz), (x0, y0, hz)))
    return tris


def write_ascii_stl(
    path: Path,
    solid_name: str,
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
) -> None:
    """Saf Python ile dış bağımlılık olmadan ASCII STL dosyası yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"solid {solid_name}"]
    for v0, v1, v2 in tris:
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        nx, ny, nz = nx / norm, ny / norm, nz / norm
        lines.append(f"  facet normal {nx:.6f} {ny:.6f} {nz:.6f}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6f} {v0[1]:.6f} {v0[2]:.6f}")
        lines.append(f"      vertex {v1[0]:.6f} {v1[1]:.6f} {v1[2]:.6f}")
        lines.append(f"      vertex {v2[0]:.6f} {v2[1]:.6f} {v2[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {solid_name}\n")
    path.write_text("\n".join(lines), encoding="utf-8")
