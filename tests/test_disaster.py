"""
Unit Tests for Disaster & Environmental Hazard Intelligence Engine
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from src.disaster_engine import DisasterHazardEngine, KNOWN_DISASTER_ZONES


class TestDisasterEngine(unittest.TestCase):
    def setUp(self):
        self.engine = DisasterHazardEngine()

    def test_disaster_database_loaded(self):
        self.assertGreater(len(KNOWN_DISASTER_ZONES), 4)
        df = self.engine.get_all_disaster_zones_df()
        self.assertFalse(df.empty)
        self.assertIn("category", df.columns)
        self.assertIn("warning_message", df.columns)

    def test_detect_hazards_near_mumbai_pune(self):
        # MPEW Khandala coordinates approx 18.7562, 73.3768
        hazards = self.engine.detect_hazards_near_point(18.7562, 73.3768, radius_km=25.0, weather="Heavy Rain", month=7)
        self.assertGreater(len(hazards), 0)
        top_h = hazards[0]
        self.assertIn("distance_km", top_h)
        self.assertIn("current_severity", top_h)
        self.assertEqual(top_h["category"], "Landslide")


if __name__ == "__main__":
    unittest.main()
