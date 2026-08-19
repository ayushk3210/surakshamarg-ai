"""
Disaster & Environmental Hazard Intelligence Engine for SurakshaMarg
Models localized weather extremes, flood/waterlogging vulnerability, dense fog corridors,
and landslide zones across Indian highway networks without external paid APIs.
"""

import math
import pandas as pd
import numpy as np


# Open Environmental Hazard Database across Indian Highway Corridors
KNOWN_DISASTER_ZONES = [
    # Monsoon Flood & Waterlogged Underpass Hazards
    {
        "hazard_id": "HAZ-FLD-01",
        "name": "Minto Bridge Underpass Flood Basin",
        "state": "Delhi",
        "city": "Central Delhi",
        "nh_corridor": "Urban Arterial (Connaught Place)",
        "hazard_type": "Severe Waterlogging / Underpass Submersion",
        "category": "Flood",
        "lat": 28.6365,
        "lon": 77.2274,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.95,
        "typical_water_depth_cm": 60,
        "safe_speed_limit_kmh": 20,
        "warning_message": "🌊 Extreme Waterlogging Hazard: Underpass prone to flooding during heavy showers. Exercise caution or use flyover bypass."
    },
    {
        "hazard_id": "HAZ-FLD-02",
        "name": "Mumbai Western Express Highway - Milan Subway",
        "state": "Maharashtra",
        "city": "Mumbai",
        "nh_corridor": "WEH / State Highway",
        "hazard_type": "Tidal / Monsoon Inundation",
        "category": "Flood",
        "lat": 19.0882,
        "lon": 72.8421,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.92,
        "typical_water_depth_cm": 45,
        "safe_speed_limit_kmh": 25,
        "warning_message": "🌊 High Inundation Zone: Water accumulation on low-lying stretches. Maintain 4-second gap."
    },
    {
        "hazard_id": "HAZ-FLD-03",
        "name": "Bengaluru Silk Board Low-Lying Storm Basin",
        "state": "Karnataka",
        "city": "Bengaluru Urban",
        "nh_corridor": "Hosur Road / Outer Ring Road",
        "hazard_type": "Flash Urban Flooding",
        "category": "Flood",
        "lat": 12.9174,
        "lon": 77.6238,
        "risk_level": "High",
        "monsoon_risk_factor": 0.85,
        "typical_water_depth_cm": 35,
        "safe_speed_limit_kmh": 30,
        "warning_message": "🌊 Urban Flood Surge: Aquaplaning risk near junction ramps during rain."
    },
    {
        "hazard_id": "HAZ-FLD-04",
        "name": "NH-66 Coastal Konkan Flood Stretch, Chiplun",
        "state": "Maharashtra",
        "city": "Ratnagiri",
        "nh_corridor": "NH-66 (Mumbai-Goa)",
        "hazard_type": "River Overflow / Highway Submersion",
        "category": "Flood",
        "lat": 17.5321,
        "lon": 73.5184,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.96,
        "typical_water_depth_cm": 70,
        "safe_speed_limit_kmh": 20,
        "warning_message": "🌊 Vashishti River Flood Surge: Low-lying highway stretch subject to seasonal river backflow."
    },
    {
        "hazard_id": "HAZ-FLD-05",
        "name": "NH-27 Brahmaputra Flood Corridor, Kaziranga",
        "state": "Assam",
        "city": "Golaghat",
        "nh_corridor": "NH-27",
        "hazard_type": "Monsoon Wildlife Flood Crossing",
        "category": "Flood",
        "lat": 26.5824,
        "lon": 93.1712,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.94,
        "typical_water_depth_cm": 50,
        "safe_speed_limit_kmh": 40,
        "warning_message": "🌊 Flood Inundation & Animal Corridor: Speed limit restricted to 40 km/h with high flood markers."
    },

    # Dense Winter Fog & Thermal Inversion Corridors
    {
        "hazard_id": "HAZ-FOG-01",
        "name": "NH-44 Panipat-Karnal Fog Blind Zone",
        "state": "Haryana",
        "city": "Karnal",
        "nh_corridor": "NH-44",
        "hazard_type": "Dense Radiation Fog (Visibility < 50m)",
        "category": "Fog",
        "lat": 29.6857,
        "lon": 76.9905,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.30,
        "winter_fog_risk_factor": 0.95,
        "safe_speed_limit_kmh": 45,
        "warning_message": "🌫️ Zero Visibility Fog Zone: High pileup risk. Switch on fog lights and maintain lane discipline."
    },
    {
        "hazard_id": "HAZ-FOG-02",
        "name": "Yamuna Expressway Mathura Fog Sector",
        "state": "Uttar Pradesh",
        "city": "Mathura",
        "nh_corridor": "Yamuna Expressway",
        "hazard_type": "Dense Smog & Fog Corridor",
        "category": "Fog",
        "lat": 27.6124,
        "lon": 77.7214,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.25,
        "winter_fog_risk_factor": 0.96,
        "safe_speed_limit_kmh": 50,
        "warning_message": "🌫️ High-Speed Fog Blindspot: Multiple vehicle pileup risk. Use reflective lane markers."
    },

    # Landslide & Mountain Ghat Hazards
    {
        "hazard_id": "HAZ-LND-01",
        "name": "Mumbai-Pune Expressway Bhor Ghat Landslide Cut",
        "state": "Maharashtra",
        "city": "Raigad / Lonavala",
        "nh_corridor": "NE-2 (MPEW)",
        "hazard_type": "Rockfall & Mountain Slope Failure",
        "category": "Landslide",
        "lat": 18.7610,
        "lon": 73.3680,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.92,
        "safe_speed_limit_kmh": 40,
        "warning_message": "⛰️ Rockfall / Landslide Warning: Active rockfall netting zone during heavy precipitation."
    },
    {
        "hazard_id": "HAZ-LND-02",
        "name": "NH-75 Shiradi Ghat Landslide Stretch",
        "state": "Karnataka",
        "city": "Hassan / Sakleshpur",
        "nh_corridor": "NH-75 (Bengaluru-Mangaluru)",
        "hazard_type": "Ghat Slope Slippage & Mudslide",
        "category": "Landslide",
        "lat": 12.8941,
        "lon": 75.6412,
        "risk_level": "Critical",
        "monsoon_risk_factor": 0.90,
        "safe_speed_limit_kmh": 35,
        "warning_message": "⛰️ Active Ghat Mudslide Hazard: Single-lane traffic control in effect during monsoon."
    }
]


def haversine_km(lat1, lon1, lat2, lon2):
    """Calculates distance in kilometers between two GPS coordinates."""
    R = 6371.0088
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return R * 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


class DisasterHazardEngine:
    def __init__(self):
        self.hazard_db = KNOWN_DISASTER_ZONES

    def detect_hazards_near_point(self, lat, lon, radius_km=15.0, weather="Clear", month=7):
        """
        Finds all active environmental and disaster hazards within a radius of given point.
        Calculates dynamic activation based on current weather condition and month.
        """
        active_hazards = []
        is_monsoon = month in [6, 7, 8, 9]
        is_winter = month in [11, 12, 1, 2]
        
        for h in self.hazard_db:
            dist = haversine_km(lat, lon, h["lat"], h["lon"])
            if dist <= radius_km:
                # Dynamic severity adjustment
                h_copy = h.copy()
                h_copy["distance_km"] = round(dist, 2)
                h_copy["distance_meters"] = int(dist * 1000)
                
                # Active risk multiplier
                if h["category"] == "Flood":
                    if weather == "Heavy Rain" or is_monsoon:
                        h_copy["current_severity"] = "Critical / Active Flooding"
                        h_copy["risk_score"] = 92
                    else:
                        h_copy["current_severity"] = "Low (Dry Condition)"
                        h_copy["risk_score"] = 25
                elif h["category"] == "Fog":
                    if weather == "Dense Fog" or (is_winter and weather in ["Mist/Drizzle", "Cloudy"]):
                        h_copy["current_severity"] = "Critical / Dense Fog"
                        h_copy["risk_score"] = 94
                    else:
                        h_copy["current_severity"] = "Normal Visibility"
                        h_copy["risk_score"] = 20
                elif h["category"] == "Landslide":
                    if weather == "Heavy Rain" or is_monsoon:
                        h_copy["current_severity"] = "High Landslide Alert"
                        h_copy["risk_score"] = 88
                    else:
                        h_copy["current_severity"] = "Moderate Slope Hazard"
                        h_copy["risk_score"] = 40
                else:
                    h_copy["current_severity"] = "Moderate"
                    h_copy["risk_score"] = 50
                    
                active_hazards.append(h_copy)
                
        active_hazards.sort(key=lambda x: x["distance_km"])
        return active_hazards

    def get_all_disaster_zones_df(self):
        """Returns dataframe of all disaster risk coordinates for GIS mapping."""
        return pd.DataFrame(self.hazard_db)


if __name__ == "__main__":
    engine = DisasterHazardEngine()
    hazards = engine.detect_hazards_near_point(18.7562, 73.3768, radius_km=25.0, weather="Heavy Rain")
    print(f"Detected {len(hazards)} disaster hazards near Khandala / MPEW:")
    for h in hazards:
        print(f" -> [{h['category']}] {h['name']} ({h['distance_km']} km away) - {h['current_severity']}")
