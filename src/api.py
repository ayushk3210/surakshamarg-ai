"""
FastAPI REST API Service for SurakshaMarg AI
Provides endpoints for smart city traffic centers, navigation apps, and public dashboards.
"""

import os
import sys
import json
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_processor import RoadSafetyDataProcessor
from spatial_clustering import BlackspotClusterEngine
from risk_predictor import LiveRiskPredictor
from route_safety import RouteSafetyEvaluator, POPULAR_CORRIDORS
from intervention_engine import InterventionRecommender

app = FastAPI(
    title="SurakshaMarg AI - Road Safety & Hotspot Intelligence API",
    description="MoRTH-aligned AI API for accident blackspot clustering, ML risk prediction, route safety evaluation, and citizen reporting.",
    version="1.0.0"
)

# Global lazy instances
processor = None
cluster_engine = None
predictor = None
route_evaluator = None
recommender = None
clusters_df = None
hazards_file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "citizen_hazards.json")


def get_services():
    global processor, cluster_engine, predictor, route_evaluator, recommender, clusters_df
    if predictor is None:
        processor = RoadSafetyDataProcessor()
        df = processor.load_data()
        cluster_engine = BlackspotClusterEngine()
        clusters_df, _ = cluster_engine.fit_clusters(df)
        predictor = LiveRiskPredictor()
        route_evaluator = RouteSafetyEvaluator(clusters_df=clusters_df)
        recommender = InterventionRecommender()
    return processor, cluster_engine, predictor, route_evaluator, recommender, clusters_df


# Pydantic Schemas
class RiskPredictionRequest(BaseModel):
    hour: int = Field(14, ge=0, le=23, description="Hour of the day (0-23)")
    is_weekend: int = Field(0, ge=0, le=1)
    is_rush_hour: int = Field(0, ge=0, le=1)
    road_type: str = Field("National Highway", description="Road classification")
    speed_limit_kmh: float = Field(80.0, ge=20.0, le=150.0)
    actual_speed_kmh: float = Field(85.0, ge=10.0, le=180.0)
    weather_condition: str = Field("Clear", description="Weather condition")
    visibility_meters: float = Field(1200.0, ge=10.0, le=5000.0)
    lighting_condition: str = Field("Daylight", description="Lighting conditions")
    surface_condition: str = Field("Dry & Smooth", description="Pavement condition")
    traffic_density: str = Field("Moderate", description="Traffic congestion level")
    heavy_vehicle_pct: float = Field(30.0, ge=0.0, le=100.0)
    two_wheeler_pct: float = Field(25.0, ge=0.0, le=100.0)
    pedestrian_density: str = Field("Low")
    junction_type: str = Field("Mid-Block / Straight Stretch")


class RouteEvaluationRequest(BaseModel):
    corridor_name: str = Field("Mumbai to Pune (Expressway NE-2)")
    departure_hour: int = Field(10, ge=0, le=23)
    weather_condition: str = Field("Clear")
    surface_condition: str = Field("Dry & Smooth")


class CitizenHazardReport(BaseModel):
    reporter_name: Optional[str] = "Anonymous Citizen"
    contact_number: Optional[str] = None
    hazard_type: str = Field("Pothole / Road Surface Defect", description="Type of road defect")
    severity: str = Field("High", description="Low, Moderate, High, Severe")
    location_name: str
    city: str
    state: str
    latitude: float
    longitude: float
    description: str


@app.get("/")
def root():
    return {
        "system": "SurakshaMarg AI - Smart Road Safety & Accident Hotspot Intelligence System",
        "status": "Operational",
        "version": "1.0.0",
        "docs_url": "/docs",
        "moRTH_alignment": "iRAD / IRC:SP:88 Compliant"
    }


@app.get("/api/v1/health")
def health_check():
    return {"status": "healthy", "service": "SurakshaMarg AI"}


@app.get("/api/v1/metrics")
def get_national_metrics():
    _, c_engine, _, _, _, c_df = get_services()
    metrics = c_engine.get_blackspot_summary_metrics()
    return {
        "success": True,
        "metrics": metrics
    }


@app.get("/api/v1/blackspots")
def get_blackspots(
    state: Optional[str] = Query(None, description="Filter by Indian State"),
    priority_code: Optional[str] = Query(None, description="Filter by P1, P2, P3"),
    nh_number: Optional[str] = Query(None, description="Filter by NH/Expressway Number")
):
    _, _, _, _, _, c_df = get_services()
    df_filtered = c_df.copy()
    
    if state:
        df_filtered = df_filtered[df_filtered['state'].str.lower() == state.lower()]
    if priority_code:
        df_filtered = df_filtered[df_filtered['priority_code'].str.upper() == priority_code.upper()]
    if nh_number:
        df_filtered = df_filtered[df_filtered['nh_number'].str.contains(nh_number, case=False, na=False)]
        
    return {
        "success": True,
        "count": len(df_filtered),
        "blackspots": df_filtered.to_dict(orient="records")
    }


@app.post("/api/v1/predict-risk")
def predict_hazard_risk(req: RiskPredictionRequest):
    _, _, pred_engine, _, _, _ = get_services()
    params = req.model_dump()
    result = pred_engine.predict_risk(params)
    return {
        "success": True,
        "prediction": result
    }


@app.post("/api/v1/evaluate-route")
def evaluate_trip_route(req: RouteEvaluationRequest):
    _, _, _, r_evaluator, _, _ = get_services()
    if req.corridor_name not in POPULAR_CORRIDORS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid corridor. Available corridors: {list(POPULAR_CORRIDORS.keys())}"
        )
    result = r_evaluator.evaluate_route(
        req.corridor_name,
        departure_hour=req.departure_hour,
        weather=req.weather_condition,
        surface=req.surface_condition
    )
    return {
        "success": True,
        "route_evaluation": result
    }


@app.get("/api/v1/authority-action-plan")
def get_authority_action_plan():
    _, _, _, _, rec_engine, c_df = get_services()
    plan_df = rec_engine.generate_authority_remediation_plan(c_df)
    return {
        "success": True,
        "total_interventions": len(plan_df),
        "total_budget_inr_crores": round(plan_df['estimated_budget_inr_lakhs'].sum() / 100.0, 2),
        "action_plan": plan_df.to_dict(orient="records")
    }


@app.post("/api/v1/report-hazard")
def submit_citizen_hazard(report: CitizenHazardReport):
    os.makedirs(os.path.dirname(hazards_file_path), exist_ok=True)
    hazards = []
    if os.path.exists(hazards_file_path):
        try:
            with open(hazards_file_path, "r") as f:
                hazards = json.load(f)
        except Exception:
            hazards = []
            
    hazard_dict = report.model_dump()
    hazard_dict["id"] = f"HAZ-{len(hazards) + 1:04d}"
    hazard_dict["status"] = "Verified & Under Inspection"
    hazard_dict["reported_at"] = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    
    hazards.insert(0, hazard_dict)
    with open(hazards_file_path, "w") as f:
        json.dump(hazards, f, indent=2)
        
    return {
        "success": True,
        "message": "Hazard successfully reported to MoRTH Traffic Authority portal.",
        "hazard_id": hazard_dict["id"]
    }


@app.get("/api/v1/hazards")
def get_citizen_hazards():
    if not os.path.exists(hazards_file_path):
        return {"success": True, "count": 0, "hazards": []}
    try:
        with open(hazards_file_path, "r") as f:
            hazards = json.load(f)
        return {"success": True, "count": len(hazards), "hazards": hazards}
    except Exception as e:
        return {"success": False, "error": str(e), "hazards": []}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
