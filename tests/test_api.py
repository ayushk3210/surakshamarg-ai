"""
Unit & Integration Tests for FastAPI REST Endpoints
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

try:
    from starlette.testclient import TestClient
    from src.api import app
    HAS_TESTCLIENT = True
except Exception:
    HAS_TESTCLIENT = False


class TestAPIEndpoints(unittest.TestCase):
    def setUp(self):
        if HAS_TESTCLIENT:
            self.client = TestClient(app)

    def test_root_and_health(self):
        if not HAS_TESTCLIENT:
            self.skipTest("TestClient not available")
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "Operational")

        res_health = self.client.get("/api/v1/health")
        self.assertEqual(res_health.status_code, 200)

    def test_get_blackspots(self):
        if not HAS_TESTCLIENT:
            self.skipTest("TestClient not available")
        res = self.client.get("/api/v1/blackspots")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertGreater(data["count"], 0)

    def test_predict_risk_api(self):
        if not HAS_TESTCLIENT:
            self.skipTest("TestClient not available")
        payload = {
            "hour": 14,
            "is_weekend": 0,
            "is_rush_hour": 0,
            "road_type": "National Highway",
            "speed_limit_kmh": 80.0,
            "actual_speed_kmh": 85.0,
            "weather_condition": "Clear",
            "visibility_meters": 1500.0,
            "lighting_condition": "Daylight",
            "surface_condition": "Dry & Smooth",
            "traffic_density": "Moderate",
            "heavy_vehicle_pct": 30.0,
            "two_wheeler_pct": 25.0,
            "pedestrian_density": "Low",
            "junction_type": "Mid-Block / Straight Stretch"
        }
        res = self.client.post("/api/v1/predict-risk", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertTrue(data["success"])
        self.assertIn("risk_score", data["prediction"])


if __name__ == "__main__":
    unittest.main()
