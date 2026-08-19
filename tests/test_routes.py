"""
Unit Tests for Route Safety Evaluator & Waypoint Hazard Assessor
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from src.route_safety import RouteSafetyEvaluator, POPULAR_CORRIDORS


class TestRouteSafety(unittest.TestCase):
    def setUp(self):
        self.evaluator = RouteSafetyEvaluator()

    def test_popular_corridors_present(self):
        self.assertIn("Mumbai to Pune (Expressway NE-2)", POPULAR_CORRIDORS)
        self.assertIn("Delhi to Jaipur (NH-48 Corridor)", POPULAR_CORRIDORS)
        self.assertIn("Bengaluru to Mysuru (Expressway NH-275)", POPULAR_CORRIDORS)

    def test_route_evaluation_output(self):
        res = self.evaluator.evaluate_route(
            "Mumbai to Pune (Expressway NE-2)",
            departure_hour=14,
            weather="Clear",
            surface="Dry & Smooth"
        )
        self.assertIn("overall_safety_score", res)
    def test_corridor_comparison(self):
        res = self.evaluator.evaluate_corridor_comparison(
            "Mumbai to Pune (Expressway NE-2)",
            departure_hour=14,
            weather="Heavy Rain"
        )
        self.assertIn("routes", res)
        self.assertIn("primary", res["routes"])
        self.assertIn("alternate_safe", res["routes"])
        self.assertIn("recommendation_reason", res)

    def test_live_navigation_ahead_radar(self):
        radar = self.evaluator.get_live_navigation_ahead_radar(
            "Mumbai to Pune (Expressway NE-2)",
            current_waypoint_idx=3,
            current_speed=95
        )
        self.assertIsNotNone(radar)
        self.assertIn("current_speed", radar)
        self.assertIn("speed_limit", radar)
        self.assertIn("voice_alert_text", radar)


if __name__ == "__main__":
    unittest.main()
