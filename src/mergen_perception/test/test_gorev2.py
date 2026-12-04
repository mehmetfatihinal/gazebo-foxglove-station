import math
import unittest
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from mergen_mission.gorev2_fsm import (
    G22State,
    G2State,
    Gorev22Config,
    Gorev22MissionFSM,
    Gorev22Observation,
    Gorev2Config,
    Gorev2MissionFSM,
    Gorev2Observation,
)
from mergen_perception.gorev2_vision_core import (
    GateDetector,
    HoopDetector,
    PrismFaceClassifier,
    PrismUnfoldingSolver,
    render_gorev22_scoreboard,
)
from mergen_sim.flight_controller import GzFlightController
from mergen_sim.gorev2_layout import (
    DEFAULT_PRISM_FACES,
    FACE_COLORS_RGB,
    GATE_POS,
    HOOP_POS,
    HOOP_RADIUS_M,
    HOOP_YAW_DEG,
    LETTER_STROKES,
    PINGER_POS,
    PRISM_POS,
    ROV_START_POS,
    ROV_START_YAW_RAD,
    build_gorev2_course,
    generate_gorev2_sdf,
    parse_prism_config,
)
from mergen_sim.sea_environment import (
    SeaDisturbanceModel,
    UnderwaterOpticsFilter,
    sea_config_for_level,
)


def _draw_synthetic_prism_face(color_name: str, letter: str, cx: int = 320, cy: int = 200, size: int = 220) -> np.ndarray:
    """gorev2_layout.py içindeki gerçek LETTER_STROKES geometrisiyle renkli üçgen yüz + beyaz harf çizer."""
    img = np.full((360, 640, 3), (163, 128, 46), dtype=np.uint8)  # turkuaz deniz arka planı
    r, g, b = FACE_COLORS_RGB[color_name]
    bgr = (int(b * 245), int(g * 245), int(r * 245))
    tri = np.array(
        [[cx, cy - int(size * 0.62)], [cx - int(size * 0.55), cy + int(size * 0.38)], [cx + int(size * 0.55), cy + int(size * 0.38)]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [tri], bgr)

    # Beyaz 3B stroke harfini aynı gorev2_layout geometrisiyle yüzün alt-ortasına çiz
    scale = size * 0.42
    lcy = cy + int(size * 0.05)
    for u_c, v_c, lu, lv, ang in LETTER_STROKES[letter]:
        ca, sa = math.cos(ang), math.sin(ang)
        hx, hy = lu * scale * 0.5, lv * scale * 0.5
        pts = []
        for lx, ly in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            wx = u_c * scale + lx * ca - ly * sa
            wy = v_c * scale + lx * sa + ly * ca
            pts.append((cx + wx, lcy - wy))
        cv2.fillPoly(img, [np.array(pts, dtype=np.int32)], (250, 250, 250))
    return img


class TestGorev2(unittest.TestCase):
    def test_sdf_generation_has_zero_meshes(self):
        faces = parse_prism_config("kirmizi:C,yesil:A,mavi:B")
        sdf_xml = generate_gorev2_sdf(faces)
        root = ET.fromstring(sdf_xml)
        models = {m.attrib["name"] for m in root.findall("./world/model")}
        self.assertIn("pinger_gate", models)
        self.assertIn("abc_prism", models)
        self.assertIn("mergeniye_rov", models)
        self.assertEqual(len(root.findall(".//mesh")), 0)

    def test_gate_detector_finds_navy_closed_frame_and_ignores_water_for_prism(self):
        img = np.full((360, 640, 3), (163, 128, 46), dtype=np.uint8)  # turkuaz deniz
        # Koyu lacivert-petrol kapalı çerçeve (referans görseldeki gibi) + üstte mavi pinger
        navy = (72, 52, 10)
        cv2.rectangle(img, (280, 90), (294, 310), navy, -1)
        cv2.rectangle(img, (466, 90), (480, 310), navy, -1)
        cv2.rectangle(img, (280, 90), (480, 104), navy, -1)
        cv2.rectangle(img, (280, 296), (480, 310), navy, -1)
        cv2.rectangle(img, (366, 52), (394, 90), (210, 148, 12), -1)  # üstteki cyan pinger

        det = GateDetector().process(img)
        self.assertTrue(det.detected)
        self.assertGreater(det.dx, 0.12)
        self.assertGreater(det.width_norm, 0.28)
        # Cyan pinger veya deniz suyu mavi prizma yüzü sanılmamalı!
        self.assertFalse(PrismFaceClassifier().process(img).detected)

        # Ekranın alt yarısını kaplayan mavi deniz tabanı/arka plan bandı da prizma sanılmamalı!
        seabed_trap = np.full((360, 640, 3), (163, 128, 46), dtype=np.uint8)
        seabed_trap[170:, :] = (245, 95, 35)  # kraliyet mavisine çok yakın dev yatay şerit
        self.assertFalse(PrismFaceClassifier().process(seabed_trap).detected)

    def test_gate_pass_never_turns_back_when_pinger_moves_behind(self):
        fsm = Gorev2MissionFSM(Gorev2Config())
        fsm.start()
        fsm.state = G2State.KAPI_GECIS
        fsm._gate_close = False  # kapı yakın eşiği tetiklenmeden kadrajdan çıksa bile!
        # 45 kHz pinger artık aracın arkasında (±170°) -> geri dönmek yerine KAPI_CIKIS'a geçmeli!
        out = fsm.step(
            0.1,
            Gorev2Observation(
                compass_deg=90.0,
                depth_m=2.9,
                pinger_valid=True,
                pinger_bearing_deg=172.0,
                gate_detected=False,
            ),
        )
        self.assertEqual(fsm.state, G2State.KAPI_CIKIS)
        self.assertGreater(out.surge, 0.4)
        self.assertEqual(out.yaw_rate, 0.0)

    def test_prism_classifier_reads_all_colors_and_letters(self):
        clf = PrismFaceClassifier()
        for cname, let in (("mavi", "A"), ("kirmizi", "B"), ("yesil", "C"), ("kirmizi", "A"), ("yesil", "B"), ("mavi", "C")):
            img = _draw_synthetic_prism_face(cname, let)
            res = clf.process(img)
            self.assertTrue(res.detected, f"{cname}:{let} tespit edilemedi")
            self.assertEqual(res.color, cname)
            self.assertEqual(res.letter, let, f"{cname}:{let} yanlış harf okundu: {res.letter} (conf={res.letter_conf:.2f})")
            self.assertGreater(res.letter_conf, 0.55)

    def test_unfolding_solver_and_closed_loop_mission(self):
        solver = PrismUnfoldingSolver(min_votes_per_face=3)
        fsm = Gorev2MissionFSM(Gorev2Config())
        fsm.start()
        ctrl = GzFlightController(max_depth_m=3.7)
        ctrl.depth_m = 0.4
        ctrl.set_armed(True)

        # Başlangıç: kapıya tamamen ters (-2.25 rad) -> önce 45 kHz pingerle dönüp geçidi bulmalı!
        rx, ry, rz = ROV_START_POS
        yaw_enu = ROV_START_YAW_RAD
        ctrl.yaw_compass_deg = (90.0 - math.degrees(yaw_enu)) % 360.0
        ctrl.set_armed(True)
        dt = 0.1
        crossed_gate_y = None
        crossed_gate_z = None
        min_x_after_gate = 999.0

        for step in range(1500):
            t = step * dt
            depth = max(0.0, -rz)
            compass = (90.0 - math.degrees(yaw_enu)) % 360.0
            ctrl.depth_m = depth
            ctrl.yaw_compass_deg = compass

            # 1) Pasif pinger kerterizi
            pdx, pdy = PINGER_POS[0] - rx, PINGER_POS[1] - ry
            p_bearing = math.degrees(math.atan2(pdx, pdy)) % 360.0
            p_rel = ((p_bearing - compass + 180.0) % 360.0) - 180.0

            # 2) Kapı ön kamerada mı? (kapının batısından x < 7.3 bakarken görüş açısında)
            gdx, gdy, gdz = GATE_POS[0] - rx, GATE_POS[1] - ry, GATE_POS[2] - rz
            g_dist = math.hypot(gdx, gdy)
            g_bearing = math.degrees(math.atan2(gdx, gdy)) % 360.0
            g_rel = ((g_bearing - compass + 180.0) % 360.0) - 180.0
            gate_vis = (rx < GATE_POS[0] - 0.35) and (1.2 < g_dist < 6.5) and (abs(g_rel) < 32.0)
            gate_dx = max(-1.0, min(1.0, g_rel / 35.0)) if gate_vis else 0.0
            gate_dy = max(-1.0, min(1.0, -gdz / max(1.0, g_dist))) if gate_vis else 0.0
            gate_w = min(1.0, 2.2 / max(0.5, g_dist * 1.4)) if gate_vis else 0.0

            # 3) Prizma ön kamerada mı? (kapıyı geçtikten sonra x > 8.0)
            prdx, prdy = PRISM_POS[0] - rx, PRISM_POS[1] - ry
            pr_dist = math.hypot(prdx, prdy)
            pr_bearing = math.degrees(math.atan2(prdx, prdy)) % 360.0
            pr_rel = ((pr_bearing - compass + 180.0) % 360.0) - 180.0
            prism_vis = (rx > GATE_POS[0] + 0.5) and (0.9 < pr_dist < 6.0) and (abs(pr_rel) < 34.0)
            prism_dx = max(-1.0, min(1.0, pr_rel / 35.0)) if prism_vis else 0.0
            prism_area = min(0.35, 0.35 / max(0.8, pr_dist * pr_dist)) if prism_vis else 0.0

            # Prizma yüz okuma (aracın prizmaya göre bulunduğu yön en yakın dış normale bakan yüzü görür)
            if prism_vis and abs(prism_dx) < 0.35 and pr_dist < 3.4:
                vec_deg = math.degrees(math.atan2(ry - PRISM_POS[1], rx - PRISM_POS[0]))
                best_face = min(
                    DEFAULT_PRISM_FACES,
                    key=lambda f: abs(((vec_deg - f[0] + 180.0) % 360.0) - 180.0),
                )
                solver.add_observation(compass, best_face[1], best_face[2], 0.90)

            obs = Gorev2Observation(
                compass_deg=compass,
                depth_m=depth,
                pinger_valid=True,
                pinger_bearing_deg=p_rel,
                gate_detected=gate_vis,
                gate_dx=gate_dx,
                gate_dy=gate_dy,
                gate_width_norm=gate_w,
                prism_detected=prism_vis,
                prism_dx=prism_dx,
                prism_area_ratio=prism_area,
                prism_faces_locked=len(solver.locked_faces()),
                prism_solved=solver.is_solved(),
            )
            out = fsm.step(dt, obs)
            if out.target_depth_m is not None:
                ctrl.set_depth(out.target_depth_m)
            ctrl.set_cmd(out.surge, out.sway, 0.0, out.yaw_rate, t)
            vx, vy, vz, wz, _ = ctrl.compute(t)

            prev_x = rx
            cyaw, syaw = math.cos(yaw_enu), math.sin(yaw_enu)
            rx += (vx * cyaw - vy * syaw) * dt
            ry += (vx * syaw + vy * cyaw) * dt
            rz = min(0.0, max(-3.8, rz + vz * dt))
            yaw_enu += wz * dt

            if prev_x < GATE_POS[0] <= rx:
                crossed_gate_y = ry
                crossed_gate_z = rz
            if fsm.gate_passed:
                min_x_after_gate = min(min_x_after_gate, rx)

            if fsm.state == G2State.BITTI:
                break

        self.assertEqual(fsm.state, G2State.BITTI, f"Görev 2 bitmedi: {fsm.state}")
        self.assertTrue(fsm.gate_passed)
        self.assertGreater(min_x_after_gate, GATE_POS[0] + 0.6, f"Araç geçitten geçtikten sonra geri çıktı: min_x={min_x_after_gate:.2f}")
        self.assertIsNotNone(crossed_gate_y, "Kapı düzleminden geçilmedi!")
        self.assertLess(abs(crossed_gate_y - GATE_POS[1]), 0.9, f"Kapı içinden geçilmedi: y={crossed_gate_y:.2f}")
        self.assertIsNotNone(crossed_gate_z, "Kapı derinliği kaydedilmedi!")
        self.assertLess(abs(crossed_gate_z - GATE_POS[2]), 0.65, f"Kapı açıklığının dışından (üst/alt) geçildi: z={crossed_gate_z:.2f} vs {GATE_POS[2]:.2f}")
        self.assertTrue(fsm.prism_solved)
        self.assertEqual(len(solver.locked_faces()), 3)
        img_out = solver.render_unfolding_image("TEST")
        self.assertEqual(img_out.shape, (480, 640, 3))

    def test_gorev22_sdf_hoop_detector_and_closed_loop_mission(self):
        # 1) Görev 2.2 SDF üretimi: green_hoop + pinger_gate + 0 harici mesh
        sdf_xml = generate_gorev2_sdf(variant="2.2")
        root = ET.fromstring(sdf_xml)
        models = {m.attrib["name"] for m in root.findall("./world/model")}
        self.assertIn("pinger_gate", models)
        self.assertIn("green_hoop", models)
        self.assertNotIn("abc_prism", models)
        self.assertEqual(len(root.findall(".//mesh")), 0)

        # 2) HoopDetector: içi boş yeşil halkayı + siyah direği doğru bulmalı, dolu yeşil bloğu reddetmeli
        img = np.full((360, 640, 3), (163, 128, 46), dtype=np.uint8)
        cv2.line(img, (410, 210), (410, 355), (18, 16, 16), 12)  # siyah direk (GateDetector da reddetmeli!)
        cv2.circle(img, (410, 145), 65, (60, 225, 40), 12)       # içi boş yeşil halka
        hdet = HoopDetector().process(img)
        self.assertTrue(hdet.detected)
        self.assertGreater(hdet.dx, 0.22)
        self.assertLess(hdet.dy, -0.10)
        self.assertFalse(GateDetector().process(img).detected)   # siyah direk lacivert kapı sanılmamalı!

        solid_blob = np.full((360, 640, 3), (163, 128, 46), dtype=np.uint8)
        cv2.circle(solid_blob, (320, 180), 70, (60, 225, 40), -1)  # içi dolu yeşil daire -> reddet!
        self.assertFalse(HoopDetector().process(solid_blob).detected)

        board = render_gorev22_scoreboard(True, True, True, "BITTI")
        self.assertEqual(board.shape, (480, 640, 3))

        # 3) Kapalı çevrim 3B Görev 2.2 simülasyonu: ters açıyla başla -> pinger geçidi (+40) -> uzak çapraz yeşil halka (+30)!
        fsm = Gorev22MissionFSM(Gorev22Config())
        fsm.start()
        ctrl = GzFlightController(max_depth_m=3.7)
        rx, ry, rz = ROV_START_POS
        yaw_enu = ROV_START_YAW_RAD
        ctrl.depth_m = 0.4
        ctrl.yaw_compass_deg = (90.0 - math.degrees(yaw_enu)) % 360.0
        ctrl.set_armed(True)

        hyaw = math.radians(HOOP_YAW_DEG)
        hnx, hny = math.cos(hyaw), math.sin(hyaw)  # halka ekseni (+X yerel -> geçitten uzaklaşan yön)
        dt = 0.1
        gate_cross = None
        hoop_cross_r = None
        prev_h_dot = (rx - HOOP_POS[0]) * hnx + (ry - HOOP_POS[1]) * hny
        for step in range(1800):
            t = step * dt
            depth = max(0.0, -rz)
            compass = (90.0 - math.degrees(yaw_enu)) % 360.0
            ctrl.depth_m = depth
            ctrl.yaw_compass_deg = compass

            pdx, pdy = PINGER_POS[0] - rx, PINGER_POS[1] - ry
            p_rel = (((math.degrees(math.atan2(pdx, pdy)) % 360.0) - compass + 180.0) % 360.0) - 180.0

            gdx, gdy, gdz = GATE_POS[0] - rx, GATE_POS[1] - ry, GATE_POS[2] - rz
            g_dist = math.hypot(gdx, gdy)
            g_rel = (((math.degrees(math.atan2(gdx, gdy)) % 360.0) - compass + 180.0) % 360.0) - 180.0
            gate_vis = (rx < GATE_POS[0] - 0.35) and (1.2 < g_dist < 6.5) and (abs(g_rel) < 32.0)
            gate_dx = max(-1.0, min(1.0, g_rel / 35.0)) if gate_vis else 0.0
            gate_dy = max(-1.0, min(1.0, -gdz / max(1.0, g_dist))) if gate_vis else 0.0
            gate_w = min(1.0, 2.2 / max(0.5, g_dist * 1.4)) if gate_vis else 0.0

            hdx, hdy, hdz = HOOP_POS[0] - rx, HOOP_POS[1] - ry, HOOP_POS[2] - rz
            h_dist = math.hypot(hdx, hdy)
            h_rel = (((math.degrees(math.atan2(hdx, hdy)) % 360.0) - compass + 180.0) % 360.0) - 180.0
            h_dot = (rx - HOOP_POS[0]) * hnx + (ry - HOOP_POS[1]) * hny
            hoop_vis = (h_dot < -0.35) and (0.9 < h_dist < 9.5) and (abs(h_rel) < 34.0)
            hoop_dx = max(-1.0, min(1.0, h_rel / 35.0)) if hoop_vis else 0.0
            hoop_dy = max(-1.0, min(1.0, -hdz / max(0.8, h_dist * 0.55))) if hoop_vis else 0.0
            hoop_w = min(1.0, (2.0 * HOOP_RADIUS_M + 0.1) / max(0.4, h_dist * 1.4)) if hoop_vis else 0.0

            obs = Gorev22Observation(
                compass_deg=compass,
                depth_m=depth,
                pinger_valid=True,
                pinger_bearing_deg=p_rel,
                gate_detected=gate_vis,
                gate_dx=gate_dx,
                gate_dy=gate_dy,
                gate_width_norm=gate_w,
                hoop_detected=hoop_vis,
                hoop_dx=hoop_dx,
                hoop_dy=hoop_dy,
                hoop_width_norm=hoop_w,
            )
            out = fsm.step(dt, obs)
            if out.target_depth_m is not None:
                ctrl.set_depth(out.target_depth_m)
            ctrl.set_cmd(out.surge, out.sway, 0.0, out.yaw_rate, t)
            vx, vy, vz, wz, _ = ctrl.compute(t)

            prev_x = rx
            cyaw, syaw = math.cos(yaw_enu), math.sin(yaw_enu)
            rx += (vx * cyaw - vy * syaw) * dt
            ry += (vx * syaw + vy * cyaw) * dt
            rz = min(0.0, max(-3.8, rz + vz * dt))
            yaw_enu += wz * dt

            if prev_x < GATE_POS[0] <= rx:
                gate_cross = (ry, rz)
            cur_h_dot = (rx - HOOP_POS[0]) * hnx + (ry - HOOP_POS[1]) * hny
            if prev_h_dot < 0.0 <= cur_h_dot:
                # Halka düzlemindeki radyal sapma (y_local ve z farkı)
                lat = -(rx - HOOP_POS[0]) * hny + (ry - HOOP_POS[1]) * hnx
                hoop_cross_r = math.hypot(lat, rz - HOOP_POS[2])
            prev_h_dot = cur_h_dot
            if fsm.state == G22State.BITTI:
                break

        self.assertEqual(fsm.state, G22State.BITTI, f"Görev 2.2 bitmedi: {fsm.state}")
        self.assertTrue(fsm.gate_passed)
        self.assertTrue(fsm.hoop_passed)
        self.assertIsNotNone(gate_cross, "1. Hedef (pinger geçidi) düzleminden geçilmedi!")
        self.assertLess(abs(gate_cross[0] - GATE_POS[1]), 0.85)
        self.assertLess(abs(gate_cross[1] - GATE_POS[2]), 0.65)
        self.assertIsNotNone(hoop_cross_r, "2. Hedef (çapraz yeşil halka) düzleminden geçilmedi!")
        self.assertLess(hoop_cross_r, HOOP_RADIUS_M - 0.25, f"Yeşil halkanın ortasından geçilmedi: r_err={hoop_cross_r:.2f} m")

    def test_real_sea_environment_clutter_randomization_and_vision_robustness(self):
        # 1) Madde 4 & 5: Zorlu deniz + domain randomization -> 0 mesh, fog, kaya/yosun/tepe ve geçit açıklığı!
        course = build_gorev2_course(variant="2.2", sea_level="harsh", seed=7, randomize=True)
        self.assertGreaterEqual(len(course.rocks), 10)
        self.assertGreaterEqual(len(course.seaweeds), 10)
        self.assertGreaterEqual(len(course.mounds), 5)
        # ROV başlangıcı geçide daima 95°..265° ters açıda olmalı
        to_gate = math.atan2(course.gate_pos[1] - course.rov_start_pos[1], course.gate_pos[0] - course.rov_start_pos[0])
        ang_diff = abs(math.degrees(((course.rov_start_yaw_rad - to_gate + math.pi) % (2.0 * math.pi)) - math.pi))
        self.assertGreater(ang_diff, 95.0)
        sdf_xml = generate_gorev2_sdf(course=course)
        root = ET.fromstring(sdf_xml)
        models = {m.attrib["name"] for m in root.findall("./world/model")}
        self.assertIn("sea_rocks", models)
        self.assertIn("sea_kelp", models)
        self.assertIn("seabed_mounds", models)
        self.assertIsNotNone(root.find("./world/scene/fog"))
        self.assertEqual(len(root.findall(".//mesh")), 0)

        # 2) Madde 2: Deniz akıntısı + dalga salınımı + gövde dönüşümü enerji korur
        sc_harsh = sea_config_for_level("harsh", seed=4)
        disturb = SeaDisturbanceModel(sc_harsh, seed=4)
        ve, vn, vz, wz = disturb.sample_world_disturbance(2.5, 0.1, 2.0)
        self.assertGreater(math.hypot(ve, vn), 0.05)
        vx, vy, vz2, wz2 = disturb.world_to_body(ve, vn, vz, wz, 0.8)
        self.assertAlmostEqual(math.hypot(vx, vy), math.hypot(ve, vn), places=5)

        # 3) Madde 1 & 4: Bulanık 'harsh' deniz suyu + koyu kayalar + yeşil yosunlar sahte tetikleme YAPMAMALI!
        opt = UnderwaterOpticsFilter(sc_harsh, seed=4)
        clutter_only = np.full((360, 640, 3), (108, 92, 28), dtype=np.uint8)
        clutter_only[210:, :] = (130, 132, 92)
        # İki yana koyu kayalar (sahte geçit tuzağı!) ve 3 öbek yeşil yosun (sahte halka/prizma tuzağı!)
        cv2.rectangle(clutter_only, (90, 220), (190, 320), (42, 36, 18), -1)
        cv2.rectangle(clutter_only, (440, 225), (540, 325), (42, 36, 18), -1)
        for kx in (150, 310, 470):
            cv2.rectangle(clutter_only, (kx - 14, 180), (kx + 14, 340), (42, 128, 22), -1)
            cv2.rectangle(clutter_only, (kx + 8, 195), (kx + 28, 340), (42, 128, 22), -1)
        murky_clutter = opt.apply(clutter_only, 3.0)
        self.assertFalse(GateDetector().process(murky_clutter).detected, "Bulanık su / koyu kayalar geçit sanılmamalı!")
        self.assertFalse(HoopDetector().process(murky_clutter).detected, "Yeşil deniz yosunları halka sanılmamalı!")
        self.assertFalse(PrismFaceClassifier().process(murky_clutter).detected, "Yeşil yosunlar prizma sanılmamalı!")

        # 4) Gerçek hedefler 'harsh' optik altında bile yüksek doğrulukla algılanmalı!
        gate_scene = clutter_only.copy()
        cv2.rectangle(gate_scene, (220, 75), (238, 285), (66, 46, 8), -1)
        cv2.rectangle(gate_scene, (422, 75), (440, 285), (66, 46, 8), -1)
        cv2.rectangle(gate_scene, (220, 75), (440, 93), (66, 46, 8), -1)
        cv2.rectangle(gate_scene, (220, 267), (440, 285), (66, 46, 8), -1)
        self.assertTrue(GateDetector().process(opt.apply(gate_scene, 4.0)).detected)

        hoop_scene = clutter_only.copy()
        cv2.circle(hoop_scene, (330, 145), 62, (62, 212, 16), 12)
        self.assertTrue(HoopDetector().process(opt.apply(hoop_scene, 4.0)).detected)

        clf = PrismFaceClassifier()
        for cname, let in (("kirmizi", "B"), ("yesil", "C"), ("mavi", "A")):
            raw_face = _draw_synthetic_prism_face(cname, let)
            res = clf.process(opt.apply(raw_face, 5.0))
            self.assertTrue(res.detected, f"Harsh denizde {cname}:{let} tespit edilemedi")
            self.assertEqual(res.color, cname)
            self.assertEqual(res.letter, let, f"Harsh denizde {cname}:{let} yanlış okundu: {res.letter}")


if __name__ == "__main__":
    unittest.main()
