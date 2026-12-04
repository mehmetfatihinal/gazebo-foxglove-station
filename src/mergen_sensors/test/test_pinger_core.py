import unittest

from mergen_sensors.pinger_core import normalize_bearing_deg, parse_pinger_line


class TestPingerCore(unittest.TestCase):
    def test_parse_formats_and_offset(self):
        self.assertEqual(parse_pinger_line('{"bearing_deg": 25.5, "intensity": 210}'), (25.5, 210))
        self.assertEqual(parse_pinger_line("-42.0,165"), (-42.0, 165))
        self.assertEqual(parse_pinger_line("15.0"), (15.0, 180))
        # Ofset ile sarma (170 + 25 = 195 -> -165°)
        deg, inten = parse_pinger_line("170.0,200", bearing_offset_deg=25.0)
        self.assertAlmostEqual(deg, -165.0)
        self.assertEqual(inten, 200)
        self.assertAlmostEqual(normalize_bearing_deg(540.0), -180.0)

    def test_reject_invalid_lines(self):
        self.assertIsNone(parse_pinger_line(""))
        self.assertIsNone(parse_pinger_line("NO_SIGNAL"))
        self.assertIsNone(parse_pinger_line('{"foo": 1}'))


if __name__ == "__main__":
    unittest.main()
