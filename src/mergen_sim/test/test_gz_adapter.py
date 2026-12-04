from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from mergen_sim.flight_controller import GzFlightController, quat_to_rpy_deg
from mergen_sim.pool_layout import (
    ANOMALY_OBJECTS,
    ANOMALY_SHAPES,
    TRACK_CORNER_COUNT,
    WORLD_OBJECTS,
    extrude_polygon_triangles,
    shape_polygon_2d,
)


class TestGzAdapter(unittest.TestCase):
    def test_world_objects_include_hard_track_and_all_zones(self):
        names = {o[0] for o in WORLD_OBJECTS}
        for leg in range(1, 7):
            self.assertIn(f"rb_leg{leg}_red", names)
            self.assertIn(f"rb_leg{leg}_blk", names)
        self.assertEqual(TRACK_CORNER_COUNT, 5)
        self.assertIn("dark_lane_main", names)
        self.assertIn("gate_top_bar", names)
        self.assertIn("orbit_buoy_ball", names)
        self.assertIn("finish_mid", names)

    def test_sdf_matches_pool_layout_and_anomalies(self):
        pkg_root = Path(__file__).resolve().parents[1]
        sdf_path = pkg_root / "worlds" / "teknofest_pool.sdf"
        root = ET.parse(sdf_path).getroot()
        sdf_models = {m.attrib["name"] for m in root.findall("./world/model")}
        for name, *_ in WORLD_OBJECTS:
            self.assertIn(name, sdf_models, f"SDF dünyasında eksik nesne: {name}")
        for name, _shape, *_ in ANOMALY_OBJECTS:
            self.assertIn(name, sdf_models, f"SDF dünyasında eksik anomali: {name}")
        # Harici mesh URI'si olmamalı — tüm anomaliler saf SDF box/cylinder ilkelleriyle çizilmeli
        self.assertEqual(len(root.findall(".//mesh")), 0, "SDF içinde harici <mesh> kalmamalı")
        self.assertIn("pool_navy_tiles", sdf_models)
        navy_node = root.find("./world/model[@name='pool_navy_tiles']")
        self.assertGreater(len(navy_node.findall("./link/visual")), 150)
        self.assertIn("mergeniye_rov", sdf_models)

    def test_anomaly_shapes_triangulate_cleanly(self):
        for shape in ANOMALY_SHAPES:
            pts = shape_polygon_2d(shape, radius=1.0)
            self.assertGreaterEqual(len(pts), 3)
            tris = extrude_polygon_triangles(pts, height=1.0)
            self.assertEqual(len(tris), 4 * len(pts))

    def test_flight_controller_arm_depth_and_estop(self):
        ctrl = GzFlightController()
        vx, vy, vz, wz, eff = ctrl.compute(1.0)
        self.assertEqual((vx, vy, vz, wz), (0.0, 0.0, 0.0, 0.0))

        ctrl.set_armed(True)
        ctrl.depth_m = 0.5
        ctrl.set_depth(1.5)
        vx, vy, vz, wz, eff = ctrl.compute(1.1)
        self.assertLess(vz, 0.0)
        self.assertGreater(eff[4], 0.0)

        ctrl.estop()
        vx, vy, vz, wz, eff = ctrl.compute(1.2)
        self.assertEqual(eff, [0.0] * 8)

    def test_quat_to_rpy_identity(self):
        r, p, y = quat_to_rpy_deg(0.0, 0.0, 0.0, 1.0)
        self.assertAlmostEqual(r, 0.0)
        self.assertAlmostEqual(p, 0.0)
        self.assertAlmostEqual(y, 0.0)


if __name__ == "__main__":
    unittest.main()
