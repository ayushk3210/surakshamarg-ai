"""
Risk Predictor & Inference Engine for SurakshaMarg AI
Provides real-time road accident risk inference, severity probability breakdown,
and explainable factor attribution for live dashboard simulation and API services.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_processor import RoadSafetyDataProcessor, CATEGORICAL_COLUMNS


class LiveRiskPredictor:
    def __init__(self, models_dir=None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "models")
            
        pipeline_path = os.path.join(models_dir, "risk_model_pipeline.joblib")
        preprocessor_path = os.path.join(models_dir, "preprocessors.joblib")
        
        if not os.path.exists(pipeline_path) or not os.path.exists(preprocessor_path):
            raise FileNotFoundError("Model artifacts not found. Run model_trainer.py first.")
            
        pipeline_data = joblib.load(pipeline_path)
        preprocessors = joblib.load(preprocessor_path)
        
        self.classifier = pipeline_data["classifier"]
        self.regressor = pipeline_data["regressor"]
        self.feature_names = pipeline_data["feature_names"]
        self.classes = pipeline_data["classes"]
        
        self.processor = RoadSafetyDataProcessor()
        self.processor.label_encoders = preprocessors["label_encoders"]
        self.processor.target_encoder = preprocessors["target_encoder"]
        self.processor.feature_names = self.feature_names
        self.processor.is_fitted = True

    def predict_risk(self, params):
        """
        Runs real-time prediction for given road, weather, and traffic conditions.
        Returns:
            - risk_score: float (0.0 to 100.0)
            - risk_level: str ("Low Risk", "Moderate Risk", "High Risk", "Severe / Critical Risk")
            - severity_class: str
            - class_probabilities: dict
            - contributing_factors: list of dicts with percentage impact
            - safety_advisories: list of actionable alerts
        """
        # Transform input
        X = self.processor.transform_single_input(params)
        
        # Predict continuous risk score
        raw_risk_score = float(self.regressor.predict(X)[0])
        risk_score = round(float(np.clip(raw_risk_score, 5.0, 99.0)), 1)
        
        # Predict severity class and probabilities
        class_idx = int(self.classifier.predict(X)[0])
        severity_class = self.classes[class_idx]
        
        if hasattr(self.classifier, "predict_proba"):
            probs = self.classifier.predict_proba(X)[0]
            class_probabilities = {
                cls_name: round(float(prob) * 100, 1)
                for cls_name, prob in zip(self.classes, probs)
            }
        else:
            class_probabilities = {severity_class: 100.0}
            
        # Determine human-readable risk category
        if risk_score >= 80 or severity_class == "Fatal / Critical":
            risk_level = "Severe / Critical Risk"
            risk_color = "#E63946" # Red
            badge_icon = "🚨"
        elif risk_score >= 60 or severity_class == "High Severity":
            risk_level = "High Risk"
            risk_color = "#F4A261" # Orange
            badge_icon = "⚠️"
        elif risk_score >= 35:
            risk_level = "Moderate Risk"
            risk_color = "#E9C46A" # Yellow
            badge_icon = "⚡"
        else:
            risk_level = "Low Risk"
            risk_color = "#2A9D8F" # Teal/Green
            badge_icon = "✅"
            
        # Explainable factor attribution breakdown
        contributing_factors = self._compute_factor_attribution(params, risk_score)
        safety_advisories = self._generate_safety_advisories(params, risk_level)
        
        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "badge_icon": badge_icon,
            "predicted_severity": severity_class,
            "class_probabilities": class_probabilities,
            "contributing_factors": contributing_factors,
            "safety_advisories": safety_advisories
        }

    def _compute_factor_attribution(self, params, risk_score):
        """Calculates relative percentage influence of each environmental/driver factor."""
        factors = []
        
        # Surface condition impact
        surface = params.get('surface_condition', 'Dry & Smooth')
        if surface in ['Wet / Waterlogged', 'Oil / Slippery']:
            factors.append({"factor": "Adverse Surface (Wet/Oil)", "impact_pct": 32, "hazard_level": "High"})
        elif surface in ['Potholed / Damaged', 'Under Construction']:
            factors.append({"factor": "Damaged Road / Potholes", "impact_pct": 28, "hazard_level": "High"})
            
        # Speed factor
        actual_speed = params.get('actual_speed_kmh', 60)
        speed_limit = params.get('speed_limit_kmh', 60)
        if actual_speed > speed_limit:
            delta = actual_speed - speed_limit
            pct = min(40, int(15 + delta * 1.5))
            factors.append({"factor": f"Excess Speed (+{delta:.0f} km/h over limit)", "impact_pct": pct, "hazard_level": "High"})
            
        # Lighting / Night factor
        lighting = params.get('lighting_condition', 'Daylight')
        hour = params.get('hour', 12)
        if lighting == 'Pitch Dark (No Streetlights)':
            factors.append({"factor": "Unlit Roadway / Pitch Dark", "impact_pct": 24, "hazard_level": "Critical"})
        elif 0 <= hour <= 5:
            factors.append({"factor": "Late-Night Fatigued Traffic Window", "impact_pct": 18, "hazard_level": "Moderate"})
            
        # Weather & Visibility
        weather = params.get('weather_condition', 'Clear')
        visibility = params.get('visibility_meters', 1000)
        if weather in ['Dense Fog', 'Heavy Rain', 'Dust Storm'] or visibility < 200:
            factors.append({"factor": f"Low Visibility Weather ({weather})", "impact_pct": 26, "hazard_level": "High"})
            
        # Vulnerable mix
        two_wheeler_pct = params.get('two_wheeler_pct', 20)
        heavy_vehicle_pct = params.get('heavy_vehicle_pct', 20)
        if two_wheeler_pct > 50:
            factors.append({"factor": "High Two-Wheeler Vulnerability Density", "impact_pct": 16, "hazard_level": "Moderate"})
        if heavy_vehicle_pct > 40:
            factors.append({"factor": "High Commercial Heavy Truck Mix", "impact_pct": 15, "hazard_level": "Moderate"})
            
        # Normalize percentages
        if not factors:
            factors.append({"factor": "Nominal Baseline Roadway Flow", "impact_pct": 100, "hazard_level": "Low"})
        else:
            total = sum(f["impact_pct"] for f in factors)
            for f in factors:
                f["impact_pct"] = round((f["impact_pct"] / total) * 100, 1)
                
        factors.sort(key=lambda x: x["impact_pct"], reverse=True)
        return factors

    def _generate_safety_advisories(self, params, risk_level):
        """Generates dynamic situational advisory warnings for commuters and highway police."""
        advisories = []
        
        actual_speed = params.get('actual_speed_kmh', 60)
        speed_limit = params.get('speed_limit_kmh', 60)
        weather = params.get('weather_condition', 'Clear')
        surface = params.get('surface_condition', 'Dry & Smooth')
        lighting = params.get('lighting_condition', 'Daylight')
        hour = params.get('hour', 12)
        
        if actual_speed > speed_limit:
            advisories.append(f"⚠️ Speed Alert: Reduce speed to {speed_limit} km/h immediately to reduce stopping distance by 42%.")
            
        if surface in ['Wet / Waterlogged', 'Oil / Slippery']:
            advisories.append("🌧️ Aquaplaning Warning: Maintain a 4-second following gap and avoid harsh braking.")
            
        if weather in ['Dense Fog', 'Dust Storm']:
            advisories.append("🌫️ Visibility Hazard: Switch on low-beam headlights and hazard blinkers; maintain lane discipline.")
            
        if lighting == 'Pitch Dark (No Streetlights)' or (0 <= hour <= 5):
            advisories.append("🌙 High-Risk Night Window: Watch for unlit heavy commercial vehicles parked on shoulders.")
            
        if not advisories:
            advisories.append("✅ Road conditions within normal safety thresholds. Continue defensive driving.")
            
        return advisories


if __name__ == "__main__":
    import sys
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding='utf-8')
    predictor = LiveRiskPredictor()
    sample_input = {
        'hour': 23,
        'is_weekend': 1,
        'is_rush_hour': 0,
        'road_type': 'National Highway',
        'speed_limit_kmh': 80,
        'actual_speed_kmh': 102,
        'speed_delta_kmh': 22,
        'weather_condition': 'Dense Fog',
        'visibility_meters': 80,
        'lighting_condition': 'Pitch Dark (No Streetlights)',
        'surface_condition': 'Wet / Waterlogged',
        'traffic_density': 'Moderate',
        'heavy_vehicle_pct': 45.0,
        'two_wheeler_pct': 15.0,
        'pedestrian_density': 'Low',
        'junction_type': 'Mid-Block / Straight Stretch'
    }
    
    result = predictor.predict_risk(sample_input)
    print("Live Risk Prediction Output:")
    print(f"Risk Score: {result['risk_score']} / 100 ({result['risk_level']})")
    print(f"Predicted Severity: {result['predicted_severity']}")
    print(f"Class Probabilities: {result['class_probabilities']}")
    print(f"Contributing Factors: {result['contributing_factors']}")
    print(f"Advisories: {result['safety_advisories']}")
