"""
Unit Tests for Machine Learning Risk Predictor & Inference Engine
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from src.risk_predictor import LiveRiskPredictor


class TestRiskPredictor(unittest.TestCase):
    def setUp(self):
        self.predictor = LiveRiskPredictor()

    def test_nominal_risk_prediction(self):
        nominal_input = {
            'hour': 12,
            'is_weekend': 0,
            'is_rush_hour': 0,
            'road_type': 'National Highway',
            'speed_limit_kmh': 80,
            'actual_speed_kmh': 75,
            'weather_condition': 'Clear',
            'visibility_meters': 1800,
            'lighting_condition': 'Daylight',
            'surface_condition': 'Dry & Smooth',
            'traffic_density': 'Low',
            'heavy_vehicle_pct': 20.0,
            'two_wheeler_pct': 20.0,
            'pedestrian_density': 'Low',
            'junction_type': 'Mid-Block / Straight Stretch'
        }
        res = self.predictor.predict_risk(nominal_input)
        self.assertIn('risk_score', res)
        self.assertIn('predicted_severity', res)
        self.assertIn('contributing_factors', res)
        self.assertIn('safety_advisories', res)
        self.assertGreater(res['risk_score'], 0.0)
        self.assertLessEqual(res['risk_score'], 100.0)

    def test_extreme_hazard_risk_prediction(self):
        hazard_input = {
            'hour': 2,
            'is_weekend': 1,
            'is_rush_hour': 0,
            'road_type': 'National Highway',
            'speed_limit_kmh': 60,
            'actual_speed_kmh': 110,
            'weather_condition': 'Dense Fog',
            'visibility_meters': 50,
            'lighting_condition': 'Pitch Dark (No Streetlights)',
            'surface_condition': 'Wet / Waterlogged',
            'traffic_density': 'Moderate',
            'heavy_vehicle_pct': 55.0,
            'two_wheeler_pct': 10.0,
            'pedestrian_density': 'Low',
            'junction_type': 'T-Junction'
        }
        res = self.predictor.predict_risk(hazard_input)
        self.assertGreaterEqual(res['risk_score'], 80.0)
        self.assertIn(res['risk_level'], ["Severe / Critical Risk", "High Risk"])
        self.assertGreater(len(res['contributing_factors']), 0)


if __name__ == "__main__":
    unittest.main()
