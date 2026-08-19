"""
Intervention & Countermeasure Recommendation Engine
Maps accident hotspot patterns to Indian Roads Congress (IRC) and MoRTH engineering,
enforcement, and infrastructure guidelines with budget estimation and impact projection.
"""

import pandas as pd
import numpy as np


IRC_COUNTERMEASURES = {
    "speeding": {
        "title": "Speed Calming & Dynamic Radar Enforcement",
        "irc_code": "IRC:99-2018 & IRC:SP:88",
        "category": "Engineering & Enforcement",
        "description": "Installation of rumble strip sets, speed radar feedback displays (VMS), and solar LED blinkers.",
        "cost_inr_lakhs": 8.5,
        "fatality_reduction_pct": 38,
        "timeline_days": 30,
        "priority": "High"
    },
    "blind_curve": {
        "title": "Curve Geometric Correction & Chevron Delineation",
        "irc_code": "IRC:SP:88-2019 & IRC:67",
        "category": "Road Geometry",
        "description": "High-intensity micro-prismatic chevron signs, curve widening, and anti-skid high-friction surfacing.",
        "cost_inr_lakhs": 24.0,
        "fatality_reduction_pct": 52,
        "timeline_days": 60,
        "priority": "Critical"
    },
    "low_visibility": {
        "title": "High-Mast Solar Lighting & Raised Retro-reflective Pavement Markers",
        "irc_code": "IRC:67-2012 & IRC:35",
        "category": "Illumination & Guidance",
        "description": "Installation of solar high-mast lights at junctions, continuous thermoplastic edge lines with cat-eye studs.",
        "cost_inr_lakhs": 14.5,
        "fatality_reduction_pct": 44,
        "timeline_days": 45,
        "priority": "High"
    },
    "pedestrian_risk": {
        "title": "Grade-Separated Pedestrian Foot-Over-Bridge / Pelican Crossing",
        "irc_code": "IRC:103-2012",
        "category": "Pedestrian Safety",
        "description": "Construct accessible Foot-Over-Bridge with ramps/elevators, tactile paving, and signalized Pelican crossing.",
        "cost_inr_lakhs": 65.0,
        "fatality_reduction_pct": 68,
        "timeline_days": 90,
        "priority": "Critical"
    },
    "surface_defect": {
        "title": "Bituminous Surface Overlay & Camber Drainage Rectification",
        "irc_code": "MoRTH Section 500 & IRC:SP:42",
        "category": "Pavement Maintenance",
        "description": "Deep milling, dense bituminous macadam overlay, and side-drain clearing to prevent aquaplaning.",
        "cost_inr_lakhs": 32.0,
        "fatality_reduction_pct": 40,
        "timeline_days": 45,
        "priority": "High"
    },
    "junction_hazard": {
        "title": "Junction Channelization & Smart Adaptive Traffic Signalization",
        "irc_code": "IRC:65-2017 & IRC:106",
        "category": "Traffic Engineering",
        "description": "Traffic island channelization, dedicated left-turn slips, and AI-enabled adaptive traffic signal controllers.",
        "cost_inr_lakhs": 42.0,
        "fatality_reduction_pct": 58,
        "timeline_days": 60,
        "priority": "Critical"
    },
    "head_on_collision": {
        "title": "Crash-Tested Concrete New Jersey Median Barrier",
        "irc_code": "IRC:119-2015",
        "category": "Passive Safety",
        "description": "Installation of W-beam / concrete crash barriers along divided medians to eliminate crossover collisions.",
        "cost_inr_lakhs": 55.0,
        "fatality_reduction_pct": 74,
        "timeline_days": 75,
        "priority": "Critical"
    }
}


class InterventionRecommender:
    def __init__(self):
        self.catalog = IRC_COUNTERMEASURES

    def get_countermeasure_for_cluster(self, cluster_row):
        """Analyzes cluster traits and recommends tailor-made IRC countermeasure packages."""
        primary_cause = str(cluster_row.get('primary_cause', ''))
        road_type = str(cluster_row.get('road_type', ''))
        asi_score = cluster_row.get('asi_score', 0)
        
        selected_key = "speeding"
        
        if "Curve" in primary_cause or "Ghat" in str(cluster_row.get('blackspot_name', '')):
            selected_key = "blind_curve"
        elif "Visibility" in primary_cause or "Fog" in primary_cause:
            selected_key = "low_visibility"
        elif "Pedestrian" in primary_cause or "Jaywalking" in primary_cause:
            selected_key = "pedestrian_risk"
        elif "Pothole" in primary_cause or "Surface" in primary_cause:
            selected_key = "surface_defect"
        elif "Junction" in primary_cause or "Cross" in primary_cause:
            selected_key = "junction_hazard"
        elif "Over-speeding" in primary_cause:
            selected_key = "speeding"
        elif "Wrong Side" in primary_cause:
            selected_key = "head_on_collision"
        else:
            selected_key = "speeding"
            
        countermeasure = self.catalog[selected_key].copy()
        
        # Adjust budget based on ASI severity
        budget_multiplier = 1.0
        if asi_score > 40:
            budget_multiplier = 1.35
        elif asi_score > 25:
            budget_multiplier = 1.15
            
        countermeasure['estimated_budget_lakhs'] = round(countermeasure['cost_inr_lakhs'] * budget_multiplier, 2)
        countermeasure['key_factor'] = primary_cause if primary_cause else "Mixed Highway Hazards"
        
        return countermeasure

    def generate_authority_remediation_plan(self, clusters_df):
        """Generates full MoRTH actionable remediation blueprint for all blackspots."""
        plan_rows = []
        for _, row in clusters_df.iterrows():
            cm = self.get_countermeasure_for_cluster(row)
            plan_rows.append({
                "rank": row.get('national_rank', 0),
                "blackspot_name": row.get('blackspot_name', ''),
                "state": row.get('state', ''),
                "nh_number": row.get('nh_number', ''),
                "priority_tier": row.get('priority_tier', ''),
                "asi_score": row.get('asi_score', 0),
                "total_fatalities": row.get('total_fatalities', 0),
                "primary_cause": row.get('primary_cause', ''),
                "intervention_title": cm['title'],
                "irc_guideline": cm['irc_code'],
                "category": cm['category'],
                "estimated_budget_inr_lakhs": cm['estimated_budget_lakhs'],
                "projected_fatality_reduction": f"{cm['fatality_reduction_pct']}%",
                "execution_time": f"{cm['timeline_days']} Days",
                "description": cm['description']
            })
            
        plan_df = pd.DataFrame(plan_rows)
        return plan_df


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_processor import RoadSafetyDataProcessor
    from spatial_clustering import BlackspotClusterEngine
    
    proc = RoadSafetyDataProcessor()
    df = proc.load_data()
    engine = BlackspotClusterEngine()
    clusters, _ = engine.fit_clusters(df)
    
    recommender = InterventionRecommender()
    plan = recommender.generate_authority_remediation_plan(clusters)
    print("MoRTH Authority Action Plan Generated:")
    print(plan[['rank', 'blackspot_name', 'intervention_title', 'estimated_budget_inr_lakhs', 'projected_fatality_reduction']].head(5))
