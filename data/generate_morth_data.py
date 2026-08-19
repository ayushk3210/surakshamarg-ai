"""
Data Generator for SurakshaMarg AI
Generates authentic open government-format road accident and traffic data adhering to MoRTH (Ministry of Road Transport and Highways)
and iRAD (Integrated Road Accident Database) standards across major Indian accident corridors.
"""

import numpy as np
import pandas as pd
import random
from datetime import datetime, timedelta
import os

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Major Indian Accident Corridors & Blackspot Zones with Ground-Truth Clusters
INDIAN_CORRIDORS = [
    # NH-48: Delhi - Jaipur - Mumbai - Pune - Bengaluru
    {"name": "NH-48 Bilaspur Chowk, Gurugram", "state": "Haryana", "city": "Gurugram", "nh": "NH-48", "type": "National Highway", "lat": 28.3245, "lon": 76.9214, "cluster_id": 101, "risk_base": 0.85, "speed_limit": 90},
    {"name": "NH-48 Shahjahanpur Border", "state": "Rajasthan", "city": "Alwar", "nh": "NH-48", "type": "National Highway", "lat": 27.9731, "lon": 76.5812, "cluster_id": 102, "risk_base": 0.78, "speed_limit": 90},
    {"name": "NH-48 Kherki Daula Toll Plaza", "state": "Haryana", "city": "Gurugram", "nh": "NH-48", "type": "National Highway", "lat": 28.4063, "lon": 76.9854, "cluster_id": 103, "risk_base": 0.72, "speed_limit": 80},
    {"name": "NH-48 Manor Blackspot, Palghar", "state": "Maharashtra", "city": "Palghar", "nh": "NH-48", "type": "National Highway", "lat": 19.7289, "lon": 72.9156, "cluster_id": 104, "risk_base": 0.88, "speed_limit": 80},
    {"name": "NH-48 Khambatki Ghat Curve", "state": "Maharashtra", "city": "Satara", "nh": "NH-48", "type": "National Highway", "lat": 18.0124, "lon": 74.0041, "cluster_id": 105, "risk_base": 0.92, "speed_limit": 60},
    {"name": "NH-48 Hubballi Bypass Intersection", "state": "Karnataka", "city": "Dharwad", "nh": "NH-48", "type": "National Highway", "lat": 15.3421, "lon": 75.1432, "cluster_id": 106, "risk_base": 0.82, "speed_limit": 80},
    {"name": "NH-48 Tumakuru - Sira Stretch", "state": "Karnataka", "city": "Tumakuru", "nh": "NH-48", "type": "National Highway", "lat": 13.7428, "lon": 76.8942, "cluster_id": 107, "risk_base": 0.76, "speed_limit": 100},

    # Mumbai-Pune Expressway (Yashwantrao Chavan Expressway)
    {"name": "MPEW Khandala Ghat S-Bend", "state": "Maharashtra", "city": "Lonavala", "nh": "NE-2 (MPEW)", "type": "Expressway", "lat": 18.7562, "lon": 73.3768, "cluster_id": 108, "risk_base": 0.94, "speed_limit": 60},
    {"name": "MPEW Amrutanjan Point Blind Turn", "state": "Maharashtra", "city": "Lonavala", "nh": "NE-2 (MPEW)", "type": "Expressway", "lat": 18.7610, "lon": 73.3680, "cluster_id": 109, "risk_base": 0.90, "speed_limit": 60},
    {"name": "MPEW Khalapur Toll Plaza Approach", "state": "Maharashtra", "city": "Raigad", "nh": "NE-2 (MPEW)", "type": "Expressway", "lat": 18.8256, "lon": 73.2842, "cluster_id": 110, "risk_base": 0.75, "speed_limit": 100},
    {"name": "MPEW Urse Toll Plaza Stretch", "state": "Maharashtra", "city": "Pune", "nh": "NE-2 (MPEW)", "type": "Expressway", "lat": 18.7120, "lon": 73.6514, "cluster_id": 111, "risk_base": 0.70, "speed_limit": 100},

    # NH-44: Delhi - Agra - Nagpur - Hyderabad - Bengaluru - Hosur
    {"name": "NH-44 Mukarba Chowk, Delhi", "state": "Delhi", "city": "North Delhi", "nh": "NH-44", "type": "National Highway", "lat": 28.7432, "lon": 77.1534, "cluster_id": 112, "risk_base": 0.89, "speed_limit": 70},
    {"name": "NH-44 Singhu Border Stretch", "state": "Delhi", "city": "North Delhi", "nh": "NH-44", "type": "National Highway", "lat": 28.8834, "lon": 77.1321, "cluster_id": 113, "risk_base": 0.77, "speed_limit": 80},
    {"name": "NH-44 Farah Junction, Mathura", "state": "Uttar Pradesh", "city": "Mathura", "nh": "NH-44", "type": "National Highway", "lat": 27.3241, "lon": 77.7812, "cluster_id": 114, "risk_base": 0.81, "speed_limit": 90},
    {"name": "NH-44 Dholpur Chambal Ravine Curve", "state": "Rajasthan", "city": "Dholpur", "nh": "NH-44", "type": "National Highway", "lat": 26.6912, "lon": 77.8824, "cluster_id": 115, "risk_base": 0.84, "speed_limit": 80},
    {"name": "NH-44 Mansoorabad - LB Nagar", "state": "Telangana", "city": "Hyderabad", "nh": "NH-44", "type": "National Highway", "lat": 17.3489, "lon": 78.5521, "cluster_id": 116, "risk_base": 0.79, "speed_limit": 60},
    {"name": "NH-44 Jadcherla Toll Cluster", "state": "Telangana", "city": "Mahabubnagar", "nh": "NH-44", "type": "National Highway", "lat": 16.7645, "lon": 78.1421, "cluster_id": 117, "risk_base": 0.73, "speed_limit": 100},
    {"name": "NH-44 Kurnool Dhone Ghat", "state": "Andhra Pradesh", "city": "Kurnool", "nh": "NH-44", "type": "National Highway", "lat": 15.4218, "lon": 77.8741, "cluster_id": 118, "risk_base": 0.86, "speed_limit": 80},
    {"name": "NH-44 Hosur Thally Road Junction", "state": "Tamil Nadu", "city": "Krishnagiri", "nh": "NH-44", "type": "National Highway", "lat": 12.7381, "lon": 77.8341, "cluster_id": 119, "risk_base": 0.83, "speed_limit": 70},
    {"name": "NH-44 Thoppur Ghat Hairpin Bend", "state": "Tamil Nadu", "city": "Dharmapuri", "nh": "NH-44", "type": "National Highway", "lat": 11.9421, "lon": 78.0642, "cluster_id": 120, "risk_base": 0.96, "speed_limit": 50},

    # Bengaluru-Mysuru Expressway (NH-275)
    {"name": "Bengaluru-Mysuru Exp Bidadi Bypass", "state": "Karnataka", "city": "Ramanagara", "nh": "NH-275 (Exp)", "type": "Expressway", "lat": 12.7981, "lon": 77.3871, "cluster_id": 121, "risk_base": 0.87, "speed_limit": 100},
    {"name": "Bengaluru-Mysuru Exp Maddur Overpass", "state": "Karnataka", "city": "Mandya", "nh": "NH-275 (Exp)", "type": "Expressway", "lat": 12.5841, "lon": 77.0421, "cluster_id": 122, "risk_base": 0.82, "speed_limit": 100},
    {"name": "Bengaluru-Mysuru Exp Mandya Bypass", "state": "Karnataka", "city": "Mandya", "nh": "NH-275 (Exp)", "type": "Expressway", "lat": 12.5245, "lon": 76.9014, "cluster_id": 123, "risk_base": 0.79, "speed_limit": 100},

    # NH-16: Kolkata - Bhubaneswar - Visakhapatnam - Chennai
    {"name": "NH-16 Anandapur Junction, Chennai", "state": "Tamil Nadu", "city": "Tiruvallur", "nh": "NH-16", "type": "National Highway", "lat": 13.2514, "lon": 80.1421, "cluster_id": 124, "risk_base": 0.75, "speed_limit": 80},
    {"name": "NH-16 Tuni Ghat Stretch, AP", "state": "Andhra Pradesh", "city": "Kakinada", "nh": "NH-16", "type": "National Highway", "lat": 17.3541, "lon": 82.5512, "cluster_id": 125, "risk_base": 0.81, "speed_limit": 80},
    {"name": "NH-16 Chandikhole Tri-Junction", "state": "Odisha", "city": "Jajpur", "nh": "NH-16", "type": "National Highway", "lat": 20.7021, "lon": 86.1425, "cluster_id": 126, "risk_base": 0.88, "speed_limit": 70},
    {"name": "NH-16 Kolaghat Bridge Approach", "state": "West Bengal", "city": "Purba Medinipur", "nh": "NH-16", "type": "National Highway", "lat": 22.4289, "lon": 87.8712, "cluster_id": 127, "risk_base": 0.80, "speed_limit": 80},

    # Major Urban Metro Hotspots
    {"name": "Delhi Ring Road - Kashmere Gate", "state": "Delhi", "city": "Central Delhi", "nh": "Urban Arterial", "type": "Urban Road", "lat": 28.6672, "lon": 77.2281, "cluster_id": 128, "risk_base": 0.74, "speed_limit": 50},
    {"name": "Delhi Outer Ring Road - Sarai Kale Khan", "state": "Delhi", "city": "South East Delhi", "nh": "Urban Arterial", "type": "Urban Road", "lat": 28.5892, "lon": 77.2584, "cluster_id": 129, "risk_base": 0.83, "speed_limit": 60},
    {"name": "Delhi Peeragarhi Chowk Intersect", "state": "Delhi", "city": "West Delhi", "nh": "Urban Arterial", "type": "Urban Road", "lat": 28.6781, "lon": 77.0912, "cluster_id": 130, "risk_base": 0.86, "speed_limit": 50},
    {"name": "Mumbai Western Express Highway - Goregaon Flyover", "state": "Maharashtra", "city": "Mumbai", "nh": "State Highway", "type": "Urban Arterial", "lat": 19.1624, "lon": 72.8594, "cluster_id": 131, "risk_base": 0.79, "speed_limit": 60},
    {"name": "Mumbai Eastern Express Highway - Amar Mahal Junction", "state": "Maharashtra", "city": "Mumbai", "nh": "State Highway", "type": "Urban Arterial", "lat": 19.0681, "lon": 72.9014, "cluster_id": 132, "risk_base": 0.82, "speed_limit": 60},
    {"name": "Bengaluru Central Silk Board Junction", "state": "Karnataka", "city": "Bengaluru Urban", "nh": "Urban Arterial", "type": "Urban Arterial", "lat": 12.9174, "lon": 77.6238, "cluster_id": 133, "risk_base": 0.75, "speed_limit": 50},
    {"name": "Bengaluru Hebbal Flyover Loop", "state": "Karnataka", "city": "Bengaluru Urban", "nh": "Urban Arterial", "type": "Urban Arterial", "lat": 13.0358, "lon": 77.5970, "cluster_id": 134, "risk_base": 0.84, "speed_limit": 50},
    {"name": "Bengaluru Marathahalli Bridge Junction", "state": "Karnataka", "city": "Bengaluru Urban", "nh": "Urban Arterial", "type": "Urban Arterial", "lat": 12.9562, "lon": 77.7012, "cluster_id": 135, "risk_base": 0.78, "speed_limit": 50},
    {"name": "Hyderabad Outer Ring Road - Gachibowli Interchange", "state": "Telangana", "city": "Hyderabad", "nh": "State Expressway", "type": "Expressway", "lat": 17.4401, "lon": 78.3489, "cluster_id": 136, "risk_base": 0.80, "speed_limit": 100},
    {"name": "Chennai Kathipara Cloverleaf Flyover", "state": "Tamil Nadu", "city": "Chennai", "nh": "State Highway", "type": "Urban Arterial", "lat": 13.0067, "lon": 80.2014, "cluster_id": 137, "risk_base": 0.76, "speed_limit": 60},
    {"name": "Pune Katraj Tunnel Approach SH-114", "state": "Maharashtra", "city": "Pune", "nh": "State Highway", "type": "State Highway", "lat": 18.4412, "lon": 73.8541, "cluster_id": 138, "risk_base": 0.89, "speed_limit": 50},
    {"name": "Kolkata EM Bypass - Ruby Hospital Crossing", "state": "West Bengal", "city": "Kolkata", "nh": "Urban Arterial", "type": "Urban Arterial", "lat": 22.5142, "lon": 88.3981, "cluster_id": 139, "risk_base": 0.77, "speed_limit": 50},
]

# Additional dispersed rural & state highway stretches
SECONDARY_LOCATIONS = [
    {"name": "SH-1 State Highway Alwar-Jaipur", "state": "Rajasthan", "city": "Dausa", "nh": "SH-1", "type": "State Highway", "lat": 26.8912, "lon": 76.3412, "cluster_id": 201, "risk_base": 0.65, "speed_limit": 70},
    {"name": "MDR-44 Rural Connector, Nashik", "state": "Maharashtra", "city": "Nashik", "nh": "MDR-44", "type": "Rural Road", "lat": 19.9975, "lon": 73.7898, "cluster_id": 202, "risk_base": 0.58, "speed_limit": 60},
    {"name": "SH-17 Hassan-Mysuru Road", "state": "Karnataka", "city": "Hassan", "nh": "SH-17", "type": "State Highway", "lat": 13.0033, "lon": 76.1004, "cluster_id": 203, "risk_base": 0.62, "speed_limit": 70},
    {"name": "SH-36 Tiruvannamalai Highway", "state": "Tamil Nadu", "city": "Vellore", "nh": "SH-36", "type": "State Highway", "lat": 12.9165, "lon": 79.1325, "cluster_id": 204, "risk_base": 0.60, "speed_limit": 60},
    {"name": "SH-5 Guntur-Narsaraopet Road", "state": "Andhra Pradesh", "city": "Guntur", "nh": "SH-5", "type": "State Highway", "lat": 16.3067, "lon": 80.4365, "cluster_id": 205, "risk_base": 0.61, "speed_limit": 70},
    {"name": "MDR-12 Hooghly Rural Link", "state": "West Bengal", "city": "Hooghly", "nh": "MDR-12", "type": "Rural Road", "lat": 22.8963, "lon": 88.2461, "cluster_id": 206, "risk_base": 0.52, "speed_limit": 50},
]

WEATHER_CONDITIONS = ["Clear", "Heavy Rain", "Dense Fog", "Mist/Drizzle", "Dust Storm", "Cloudy"]
WEATHER_WEIGHTS = [0.48, 0.22, 0.14, 0.08, 0.03, 0.05]

LIGHTING_CONDITIONS = ["Daylight", "Night (Lit)", "Pitch Dark (No Streetlights)", "Dusk/Dawn"]
LIGHTING_WEIGHTS = [0.45, 0.25, 0.20, 0.10]

ROAD_SURFACES = ["Dry & Smooth", "Wet / Waterlogged", "Potholed / Damaged", "Under Construction", "Oil / Slippery"]
SURFACE_WEIGHTS = [0.55, 0.23, 0.14, 0.06, 0.02]

TRAFFIC_DENSITIES = ["Low", "Moderate", "High / Congested", "Severe Gridlock"]
DENSITY_WEIGHTS = [0.25, 0.40, 0.28, 0.07]

PRIMARY_CAUSES = [
    "Over-speeding",
    "Dangerous Driving / Wrong Side",
    "Poor Visibility (Fog/Rain)",
    "Drunk & Driving",
    "Pothole / Road Surface Defect",
    "Blind Curve / Geometric Defect",
    "Brake / Mechanical Failure",
    "Pedestrian Jaywalking / Lack of Crossing",
    "Tailgating / Sudden Braking",
    "Fatigue / Asleep at Wheel"
]

JUNCTION_TYPES = ["T-Junction", "4-Way Cross Junction", "Roundabout", "Staggered / Y-Junction", "Mid-Block / Straight Stretch", "Flyover Ramp", "Cloverleaf"]


def generate_dataset(num_records=6500, output_path="morth_accident_data.csv"):
    """Generates realistic MoRTH / iRAD standard dataset."""
    all_locations = INDIAN_CORRIDORS * 4 + SECONDARY_LOCATIONS * 2
    records = []

    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 12, 31)
    date_range_days = (end_date - start_date).days

    for i in range(num_records):
        loc = random.choice(all_locations)
        
        # Spatial jitter around the hotspot location (within 500m to 1.5km)
        is_exact_cluster = np.random.rand() < 0.75
        jitter_scale = 0.0035 if is_exact_cluster else 0.015
        
        lat = loc["lat"] + np.random.normal(0, jitter_scale)
        lon = loc["lon"] + np.random.normal(0, jitter_scale)
        
        # Timestamp generation
        random_days = random.randint(0, date_range_days)
        hour_probs = np.array([
            0.03, 0.03, 0.04, 0.04, 0.03, 0.03,  # 00-05 Night/Early morning
            0.04, 0.05, 0.06, 0.06, 0.04, 0.04,  # 06-11 Morning rush
            0.03, 0.03, 0.03, 0.04, 0.05, 0.06,  # 12-17 Afternoon
            0.07, 0.08, 0.07, 0.06, 0.05, 0.04   # 18-23 Evening rush / Night
        ])
        hour_probs = hour_probs / np.sum(hour_probs)
        hour = int(np.random.choice(list(range(24)), p=hour_probs))
        minute = random.randint(0, 59)
        dt = start_date + timedelta(days=random_days, hours=hour, minutes=minute)
        
        day_of_week = dt.strftime("%A")
        is_weekend = int(day_of_week in ["Saturday", "Sunday"])
        month = dt.month
        
        # Environmental and Weather
        if month in [12, 1, 2] and loc["state"] in ["Delhi", "Haryana", "Uttar Pradesh", "Rajasthan"]:
            weather = np.random.choice(
                ["Dense Fog", "Mist/Drizzle", "Clear", "Cloudy"],
                p=[0.45, 0.25, 0.20, 0.10]
            )
        elif month in [6, 7, 8, 9]:
            weather = np.random.choice(
                ["Heavy Rain", "Mist/Drizzle", "Cloudy", "Clear"],
                p=[0.45, 0.25, 0.15, 0.15]
            )
        else:
            weather = np.random.choice(WEATHER_CONDITIONS, p=WEATHER_WEIGHTS)
            
        # Lighting depends on hour
        if 6 <= hour < 18:
            lighting = "Daylight"
        elif (18 <= hour < 19) or (5 <= hour < 6):
            lighting = "Dusk/Dawn"
        else:
            lighting = np.random.choice(["Night (Lit)", "Pitch Dark (No Streetlights)"], p=[0.55, 0.45])
            
        # Surface condition correlated with weather
        if weather == "Heavy Rain":
            surface = np.random.choice(["Wet / Waterlogged", "Oil / Slippery", "Potholed / Damaged"], p=[0.70, 0.15, 0.15])
        elif weather in ["Dense Fog", "Mist/Drizzle"]:
            surface = np.random.choice(["Wet / Waterlogged", "Dry & Smooth", "Potholed / Damaged"], p=[0.40, 0.45, 0.15])
        else:
            surface = np.random.choice(ROAD_SURFACES, p=SURFACE_WEIGHTS)
            
        # Traffic Density
        is_rush = (8 <= hour <= 11) or (17 <= hour <= 21)
        if is_rush:
            traffic_density = np.random.choice(["High / Congested", "Severe Gridlock", "Moderate"], p=[0.55, 0.25, 0.20])
        elif 0 <= hour <= 5:
            traffic_density = np.random.choice(["Low", "Moderate"], p=[0.80, 0.20])
        else:
            traffic_density = np.random.choice(TRAFFIC_DENSITIES, p=DENSITY_WEIGHTS)
            
        # Speeds and Vehicle Mix
        speed_limit = loc["speed_limit"]
        if traffic_density in ["High / Congested", "Severe Gridlock"]:
            actual_speed = max(15, speed_limit * np.random.uniform(0.3, 0.75))
        elif 0 <= hour <= 5 and loc["type"] in ["National Highway", "Expressway"]:
            actual_speed = speed_limit * np.random.uniform(0.9, 1.45)
        else:
            actual_speed = speed_limit * np.random.uniform(0.7, 1.25)
            
        heavy_vehicle_pct = np.random.uniform(15, 60) if loc["type"] in ["National Highway", "Expressway"] else np.random.uniform(5, 25)
        two_wheeler_pct = np.random.uniform(10, 35) if loc["type"] in ["National Highway", "Expressway"] else np.random.uniform(35, 75)
        pedestrian_density = "High" if loc["type"] in ["Urban Road", "Urban Arterial"] and is_rush else random.choice(["Low", "Moderate"])
        
        # Visibility distance in meters
        if weather == "Dense Fog":
            visibility = np.random.uniform(30, 150)
        elif weather == "Heavy Rain":
            visibility = np.random.uniform(100, 400)
        elif weather == "Dust Storm":
            visibility = np.random.uniform(80, 250)
        else:
            visibility = np.random.uniform(800, 2500)
            
        junction_type = np.random.choice(JUNCTION_TYPES, p=[0.20, 0.18, 0.08, 0.09, 0.25, 0.12, 0.08])
        
        # Primary cause determination
        if weather == "Dense Fog" and visibility < 100:
            primary_cause = "Poor Visibility (Fog/Rain)"
        elif actual_speed > speed_limit * 1.15:
            primary_cause = "Over-speeding"
        elif surface in ["Potholed / Damaged", "Oil / Slippery"] and np.random.rand() < 0.45:
            primary_cause = "Pothole / Road Surface Defect"
        elif lighting == "Pitch Dark (No Streetlights)" and (0 <= hour <= 4) and np.random.rand() < 0.35:
            primary_cause = np.random.choice(["Fatigue / Asleep at Wheel", "Drunk & Driving"])
        elif "Ghat" in loc["name"] or "Curve" in loc["name"] or "Bend" in loc["name"]:
            primary_cause = np.random.choice(["Blind Curve / Geometric Defect", "Over-speeding"])
        else:
            primary_cause = np.random.choice(PRIMARY_CAUSES)

        # Risk Score & Severity Calculation
        risk_calc = loc["risk_base"]
        
        if weather in ["Dense Fog", "Heavy Rain"]:
            risk_calc += 0.15
        if lighting == "Pitch Dark (No Streetlights)":
            risk_calc += 0.18
        elif lighting == "Night (Lit)":
            risk_calc += 0.06
        if surface in ["Wet / Waterlogged", "Oil / Slippery", "Potholed / Damaged"]:
            risk_calc += 0.14
        if actual_speed > speed_limit:
            risk_calc += 0.20 * ((actual_speed - speed_limit) / speed_limit)
        if 0 <= hour <= 5:
            risk_calc += 0.12
            
        risk_score = float(np.clip(risk_calc * 100 + np.random.normal(0, 5), 10, 99.5))
        
        # Casualties & Severity categorization
        if risk_score >= 82:
            fatalities = np.random.choice([1, 2, 3, 4, 0], p=[0.45, 0.25, 0.15, 0.05, 0.10])
            grievous_injuries = random.randint(1, 5)
            minor_injuries = random.randint(1, 6)
            severity_class = "Fatal / Critical"
        elif risk_score >= 60:
            fatalities = np.random.choice([0, 1, 2], p=[0.65, 0.28, 0.07])
            grievous_injuries = random.randint(1, 3)
            minor_injuries = random.randint(1, 4)
            severity_class = "High Severity"
        elif risk_score >= 35:
            fatalities = 0
            grievous_injuries = np.random.choice([0, 1], p=[0.75, 0.25])
            minor_injuries = random.randint(1, 3)
            severity_class = "Moderate Severity"
        else:
            fatalities = 0
            grievous_injuries = 0
            minor_injuries = np.random.choice([0, 1], p=[0.6, 0.4])
            severity_class = "Low / Property Damage"
            
        asi_score = (fatalities * 5) + (grievous_injuries * 3) + (minor_injuries * 1)
        vehicles_involved = random.randint(1, 4) if fatalities > 0 or grievous_injuries > 1 else random.randint(1, 2)
        
        # MoRTH IRC Intervention recommendation
        if "Over-speeding" in primary_cause or actual_speed > speed_limit:
            intervention_rec = "IRC:99 Speed Calming, Radar Speed Signs & Rumble Strips"
        elif "Curve" in primary_cause or "Bend" in loc["name"]:
            intervention_rec = "IRC:SP:88 Solar Chevron Warning & High-Friction Surfacing"
        elif "Visibility" in primary_cause or lighting == "Pitch Dark (No Streetlights)":
            intervention_rec = "IRC:67 High-Mast Solar Lighting & Cat-Eye Reflectors"
        elif "Pothole" in primary_cause or "Damaged" in surface:
            intervention_rec = "MoRTH Section 300 Bituminous Resurfacing & Drainage Rectification"
        elif "Pedestrian" in primary_cause or pedestrian_density == "High":
            intervention_rec = "IRC:103 Foot-Over-Bridge & Raised Pelican Pedestrian Crossing"
        else:
            intervention_rec = "MoRTH Highway Median Barrier & Automated ANPR Surveillance"

        record = {
            "accident_id": f"ACC-{2023 + (dt.year - 2023)}-{100000 + i}",
            "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
            "year": dt.year,
            "month": dt.month,
            "day_of_week": day_of_week,
            "hour": hour,
            "is_weekend": is_weekend,
            "is_rush_hour": int(is_rush),
            "state": loc["state"],
            "city": loc["city"],
            "location_name": loc["name"],
            "nh_number": loc["nh"],
            "road_type": loc["type"],
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "ground_truth_cluster": loc["cluster_id"],
            "speed_limit_kmh": speed_limit,
            "actual_speed_kmh": round(actual_speed, 1),
            "speed_delta_kmh": round(max(0, actual_speed - speed_limit), 1),
            "weather_condition": weather,
            "visibility_meters": round(visibility, 1),
            "lighting_condition": lighting,
            "surface_condition": surface,
            "traffic_density": traffic_density,
            "heavy_vehicle_pct": round(heavy_vehicle_pct, 1),
            "two_wheeler_pct": round(two_wheeler_pct, 1),
            "pedestrian_density": pedestrian_density,
            "junction_type": junction_type,
            "primary_cause": primary_cause,
            "fatalities": fatalities,
            "grievous_injuries": grievous_injuries,
            "minor_injuries": minor_injuries,
            "total_casualties": fatalities + grievous_injuries + minor_injuries,
            "vehicles_involved": vehicles_involved,
            "accident_severity_index_asi": asi_score,
            "severity_class": severity_class,
            "risk_score": round(risk_score, 1),
            "recommended_intervention": intervention_rec
        }
        records.append(record)

    df = pd.DataFrame(records)
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} MoRTH standard records at: {output_path}")
    return df

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_csv = os.path.join(base_dir, "data", "morth_accident_data.csv")
    generate_dataset(6500, target_csv)
