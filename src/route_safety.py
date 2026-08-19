"""
Route Safety Navigator & Live Driver Hazard HUD Engine for SurakshaMarg
Evaluates highway routes across India, detects proximity to identified blackspot clusters and disaster hazards,
computes corridor safety indices, compares alternate routes, and powers Google Maps-style live navigation alerts.
"""

import math
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_processor import RoadSafetyDataProcessor
from spatial_clustering import BlackspotClusterEngine
from risk_predictor import LiveRiskPredictor
from disaster_engine import DisasterHazardEngine, haversine_km


POPULAR_CORRIDORS = {
    "Mumbai to Pune (Expressway NE-2)": {
        "origin": "Mumbai MMR",
        "destination": "Pune, Maharashtra",
        "nh_number": "NE-2 (MPEW)",
        "distance_km": 148,
        "base_duration_hrs": 2.4,
        "routes": {
            "primary": {
                "name": "Expressway NE-2 (Direct & Fast)",
                "distance_km": 148,
                "duration_min": 145,
                "route_type": "Expressway Corridor",
                "waypoints": [
                    {"name": "Mumbai Sion Hub", "lat": 19.0435, "lon": 72.8631, "speed_limit": 60},
                    {"name": "Vashi Creek Bridge", "lat": 19.0681, "lon": 72.9984, "speed_limit": 80},
                    {"name": "Kalamboli Expressway Gateway", "lat": 19.0214, "lon": 73.1042, "speed_limit": 100},
                    {"name": "Khalapur Toll Plaza", "lat": 18.8256, "lon": 73.2842, "speed_limit": 100},
                    {"name": "Khandala Ghat S-Bend Blackspot", "lat": 18.7562, "lon": 73.3768, "speed_limit": 50},
                    {"name": "Amrutanjan Point Blind Curve", "lat": 18.7610, "lon": 73.3680, "speed_limit": 50},
                    {"name": "Lonavala Bypass Tunnel", "lat": 18.7512, "lon": 73.4112, "speed_limit": 80},
                    {"name": "Urse Toll Plaza Stretch", "lat": 18.7120, "lon": 73.6514, "speed_limit": 100},
                    {"name": "Pune Wakad Flyover", "lat": 18.5987, "lon": 73.7654, "speed_limit": 60},
                    {"name": "Pune Shivajinagar", "lat": 18.5314, "lon": 73.8446, "speed_limit": 50}
                ]
            },
            "alternate_safe": {
                "name": "Old Mumbai-Pune Highway (NH-48 via Khopoli Bypass)",
                "distance_km": 162,
                "duration_min": 175,
                "route_type": "Low-Gradient Disaster-Resilient Bypass",
                "waypoints": [
                    {"name": "Mumbai Chembur", "lat": 19.0522, "lon": 72.8994, "speed_limit": 60},
                    {"name": "Panvel Bypass NH-48", "lat": 18.9894, "lon": 73.1175, "speed_limit": 70},
                    {"name": "Chowk Junction", "lat": 18.9124, "lon": 73.2341, "speed_limit": 70},
                    {"name": "Khopoli Lower Valley Road", "lat": 18.7845, "lon": 73.3421, "speed_limit": 60},
                    {"name": "Khandala Lower Ridge Way", "lat": 18.7451, "lon": 73.3912, "speed_limit": 60},
                    {"name": "Kamshet Valley Bypass", "lat": 18.7541, "lon": 73.5612, "speed_limit": 80},
                    {"name": "Talegaon Industrial Link", "lat": 18.7241, "lon": 73.6841, "speed_limit": 70},
                    {"name": "Dehu Road Cantt", "lat": 18.6741, "lon": 73.7421, "speed_limit": 60},
                    {"name": "Pune University Circle", "lat": 18.5524, "lon": 73.8241, "speed_limit": 50}
                ]
            }
        }
    },
    "Delhi to Jaipur (NH-48 Corridor)": {
        "origin": "Delhi NCR",
        "destination": "Jaipur, Rajasthan",
        "nh_number": "NH-48",
        "distance_km": 280,
        "base_duration_hrs": 4.5,
        "routes": {
            "primary": {
                "name": "NH-48 Direct via Gurugram-Kotputli",
                "distance_km": 280,
                "duration_min": 270,
                "route_type": "Primary Highway Corridor",
                "waypoints": [
                    {"name": "Delhi Dhaula Kuan", "lat": 28.5921, "lon": 77.1612, "speed_limit": 60},
                    {"name": "Gurugram IFFCO Chowk", "lat": 28.4721, "lon": 77.0712, "speed_limit": 70},
                    {"name": "Kherki Daula Toll Plaza", "lat": 28.4063, "lon": 76.9854, "speed_limit": 70},
                    {"name": "Bilaspur Chowk Blackspot", "lat": 28.3245, "lon": 76.9214, "speed_limit": 60},
                    {"name": "Dharuhera Industrial Cross", "lat": 28.2145, "lon": 76.8124, "speed_limit": 80},
                    {"name": "Shahjahanpur Border Blackspot", "lat": 27.9731, "lon": 76.5812, "speed_limit": 70},
                    {"name": "Kotputli Bypass", "lat": 27.7021, "lon": 76.1984, "speed_limit": 90},
                    {"name": "Shahpura", "lat": 27.3912, "lon": 75.9612, "speed_limit": 90},
                    {"name": "Jaipur Chandwaji Loop", "lat": 27.1214, "lon": 75.8941, "speed_limit": 80},
                    {"name": "Jaipur City Centre", "lat": 26.9124, "lon": 75.7873, "speed_limit": 50}
                ]
            },
            "alternate_safe": {
                "name": "Delhi-Mumbai Expressway (NE-4) to Dausa & Jaipur Ring Road",
                "distance_km": 295,
                "duration_min": 235,
                "route_type": "Modern Access-Controlled Expressway",
                "waypoints": [
                    {"name": "Delhi Sohna Elevated Road", "lat": 28.4124, "lon": 77.0421, "speed_limit": 80},
                    {"name": "Sohna Expressway Interchange", "lat": 28.2412, "lon": 77.0712, "speed_limit": 120},
                    {"name": "Nuh Expressway Rest Area", "lat": 28.1124, "lon": 77.0141, "speed_limit": 120},
                    {"name": "Pinangwan Interchange", "lat": 27.8912, "lon": 77.0841, "speed_limit": 120},
                    {"name": "Alwar East Interchange", "lat": 27.5612, "lon": 76.8145, "speed_limit": 120},
                    {"name": "Dausa Interchange (NE-4 to NH-21)", "lat": 26.8912, "lon": 76.3412, "speed_limit": 100},
                    {"name": "Jaipur Ring Road Expressway", "lat": 26.8145, "lon": 75.8912, "speed_limit": 90},
                    {"name": "Jaipur City Centre", "lat": 26.9124, "lon": 75.7873, "speed_limit": 50}
                ]
            }
        }
    },
    "Bengaluru to Mysuru (Expressway NH-275)": {
        "origin": "Bengaluru Urban",
        "destination": "Mysuru, Karnataka",
        "nh_number": "NH-275 (Exp)",
        "distance_km": 145,
        "base_duration_hrs": 2.0,
        "routes": {
            "primary": {
                "name": "Bengaluru-Mysuru Access-Controlled Expressway",
                "distance_km": 145,
                "duration_min": 120,
                "route_type": "Expressway Corridor",
                "waypoints": [
                    {"name": "Bengaluru Kengeri Toll", "lat": 12.9124, "lon": 77.4812, "speed_limit": 80},
                    {"name": "Bidadi Bypass Blackspot", "lat": 12.7981, "lon": 77.3871, "speed_limit": 100},
                    {"name": "Ramanagara Bypass", "lat": 12.7145, "lon": 77.2789, "speed_limit": 100},
                    {"name": "Channapatna Craft Town", "lat": 12.6512, "lon": 77.1984, "speed_limit": 100},
                    {"name": "Maddur Overpass Blackspot", "lat": 12.5841, "lon": 77.0421, "speed_limit": 100},
                    {"name": "Mandya Bypass Junction", "lat": 12.5245, "lon": 76.9014, "speed_limit": 100},
                    {"name": "Srirangapatna River Bridge", "lat": 12.4189, "lon": 76.6912, "speed_limit": 80},
                    {"name": "Mysuru Ring Road Toll", "lat": 12.3384, "lon": 76.6612, "speed_limit": 60}
                ]
            },
            "alternate_safe": {
                "name": "Kanakapura-Malavalli Scenic Highway (NH-948)",
                "distance_km": 160,
                "duration_min": 165,
                "route_type": "Low-Speed Secondary Corridor",
                "waypoints": [
                    {"name": "Bengaluru Banashankari", "lat": 12.9254, "lon": 77.5741, "speed_limit": 50},
                    {"name": "Art of Living Kanakapura Road", "lat": 12.8341, "lon": 77.5142, "speed_limit": 70},
                    {"name": "Harohalli Industrial Area", "lat": 12.6912, "lon": 77.4512, "speed_limit": 70},
                    {"name": "Kanakapura Town", "lat": 12.5481, "lon": 77.4189, "speed_limit": 60},
                    {"name": "Malavalli Junction", "lat": 12.3841, "lon": 77.0541, "speed_limit": 70},
                    {"name": "Bannur Heritage Road", "lat": 12.3312, "lon": 76.8641, "speed_limit": 60},
                    {"name": "Mysuru East Gateway", "lat": 12.3112, "lon": 76.7012, "speed_limit": 50}
                ]
            }
        }
    }
}


class RouteSafetyEvaluator:
    def __init__(self, clusters_df=None):
        if clusters_df is None:
            proc = RoadSafetyDataProcessor()
            df = proc.load_data()
            engine = BlackspotClusterEngine()
            clusters_df, _ = engine.fit_clusters(df)
        self.clusters_df = clusters_df
        self.predictor = LiveRiskPredictor()
        self.disaster_engine = DisasterHazardEngine()

    def evaluate_corridor_comparison(self, corridor_key, departure_hour=10, weather="Clear", surface="Dry & Smooth"):
        """
        Compares Route 1 (Primary) vs Route 2 (Alternate Safest) for a given corridor.
        Returns safety scores, blackspots intercepted, flood hazards, and recommendation.
        """
        corridor = POPULAR_CORRIDORS.get(corridor_key)
        if not corridor:
            raise ValueError(f"Corridor '{corridor_key}' not found.")
            
        routes_data = {}
        for r_key, r_info in corridor["routes"].items():
            eval_res = self._evaluate_route_path(
                r_info["name"],
                r_info["waypoints"],
                corridor["nh_number"],
                r_info["distance_km"],
                r_info["duration_min"],
                departure_hour,
                weather,
                surface
            )
            routes_data[r_key] = eval_res
            
        # Determine best route
        p_safety = routes_data["primary"]["overall_safety_score"]
        a_safety = routes_data["alternate_safe"]["overall_safety_score"]
        
        if a_safety > p_safety + 10:
            recommended_route_key = "alternate_safe"
            rec_reason = f"Alternate Route is {a_safety - p_safety:.1f} pts safer with fewer high-risk blackspots."
        else:
            recommended_route_key = "primary"
            rec_reason = "Primary Route is optimal with acceptable safety margin and faster ETA."
            
        return {
            "corridor_name": corridor_key,
            "origin": corridor["origin"],
            "destination": corridor["destination"],
            "routes": routes_data,
            "recommended_route_key": recommended_route_key,
            "recommendation_reason": rec_reason
        }

    def _evaluate_route_path(self, route_name, waypoints, nh_number, distance_km, duration_min, departure_hour, weather, surface):
        """Evaluates a single path of waypoints."""
        intercepted_blackspots = []
        intercepted_disasters = []
        waypoint_details = []
        total_risk_accumulator = 0.0

        for idx, wp in enumerate(waypoints):
            wlat, wlon = wp["lat"], wp["lon"]
            wp_spd_lmt = wp.get("speed_limit", 80)
            
            # 1. Check proximity to MoRTH blackspot clusters (buffer 3.0 km)
            matched_spots = []
            for _, spot in self.clusters_df.iterrows():
                dist = haversine_km(wlat, wlon, spot["latitude"], spot["longitude"])
                if dist <= 3.0:
                    matched_spots.append({
                        "name": spot["blackspot_name"],
                        "distance_km": round(dist, 2),
                        "priority_tier": spot["priority_tier"],
                        "priority_code": spot["priority_code"],
                        "asi_score": spot["asi_score"],
                        "fatalities": spot["total_fatalities"],
                        "primary_cause": spot["primary_cause"],
                        "color_hex": spot["color_hex"]
                    })
                    
            # 2. Check proximity to disaster & flood hazard points (buffer 8.0 km)
            matched_disasters = self.disaster_engine.detect_hazards_near_point(wlat, wlon, radius_km=8.0, weather=weather)
            
            # 3. Compute live ML risk at waypoint
            is_rush = (8 <= departure_hour <= 11) or (17 <= departure_hour <= 20)
            wp_input = {
                'hour': departure_hour,
                'is_weekend': 0,
                'is_rush_hour': int(is_rush),
                'road_type': 'Expressway' if 'Expressway' in route_name or 'NE-' in nh_number else 'National Highway',
                'speed_limit_kmh': wp_spd_lmt,
                'actual_speed_kmh': wp_spd_lmt,
                'weather_condition': weather,
                'visibility_meters': 1500 if weather == "Clear" else (80 if weather == "Dense Fog" else 300),
                'lighting_condition': 'Daylight' if 6 <= departure_hour <= 18 else 'Pitch Dark (No Streetlights)',
                'surface_condition': surface,
                'traffic_density': 'High / Congested' if is_rush else 'Moderate',
                'heavy_vehicle_pct': 30.0,
                'two_wheeler_pct': 20.0,
                'pedestrian_density': 'Low',
                'junction_type': 'Mid-Block / Straight Stretch'
            }
            pred = self.predictor.predict_risk(wp_input)
            
            # Hazard penalty
            bs_penalty = sum(s["asi_score"] * 0.3 for s in matched_spots)
            disaster_penalty = sum(d["risk_score"] * 0.15 for d in matched_disasters)
            wp_risk = min(99.0, pred["risk_score"] + bs_penalty + disaster_penalty)
            total_risk_accumulator += wp_risk
            
            waypoint_details.append({
                "step_index": idx + 1,
                "name": wp["name"],
                "latitude": wlat,
                "longitude": wlon,
                "speed_limit_kmh": wp_spd_lmt,
                "waypoint_risk_score": round(wp_risk, 1),
                "risk_level": "Severe" if wp_risk >= 75 else ("High" if wp_risk >= 55 else ("Moderate" if wp_risk >= 35 else "Safe")),
                "matched_blackspots": matched_spots,
                "matched_disasters": matched_disasters
            })
            
            for ms in matched_spots:
                if not any(b["name"] == ms["name"] for b in intercepted_blackspots):
                    intercepted_blackspots.append(ms)
            for md in matched_disasters:
                if not any(d["name"] == md["name"] for d in intercepted_disasters):
                    intercepted_disasters.append(md)

        # Calculate Overall Safety Index (0 to 100)
        avg_risk = total_risk_accumulator / len(waypoints) if waypoints else 50.0
        avg_risk_normalized = (avg_risk / 100.0)
        safety_score = round(max(10.0, min(95.0, 100.0 * math.exp(-0.85 * avg_risk_normalized * (1.0 + len(intercepted_blackspots) * 0.15)))), 1)
        
        if safety_score >= 65:
            safety_label = "Optimal Safe Corridor"
            badge_color = "#10b981" # Green
        elif safety_score >= 45:
            safety_label = "Moderate Risk (Caution Advised)"
            badge_color = "#f59e0b" # Orange
        else:
            safety_label = "High Hazard Corridor"
            badge_color = "#ef4444" # Red
            
        return {
            "route_name": route_name,
            "distance_km": distance_km,
            "duration_min": duration_min,
            "duration_str": f"{duration_min // 60}h {duration_min % 60}m",
            "overall_safety_score": safety_score,
            "safety_label": safety_label,
            "badge_color": badge_color,
            "total_blackspots_count": len(intercepted_blackspots),
            "intercepted_blackspots": intercepted_blackspots,
            "total_disaster_hazards_count": len(intercepted_disasters),
            "intercepted_disasters": intercepted_disasters,
            "waypoint_details": waypoint_details
        }

    def evaluate_route(self, corridor_key, departure_hour=10, weather="Clear", surface="Dry & Smooth"):
        """Evaluates primary route and generates 24-hour timeline."""
        comp = self.evaluate_corridor_comparison(corridor_key, departure_hour, weather, surface)
        p_res = comp["routes"]["primary"].copy()
        p_res["corridor_name"] = corridor_key
        p_res["trip_safety_label"] = p_res["safety_label"]
        p_res["safety_badge_color"] = p_res["badge_color"]
        p_res["total_blackspots_intercepted"] = p_res["total_blackspots_count"]
        
        # 24 hour timeline
        timeline = []
        for h in range(24):
            # Evaluate hour
            h_comp = self.evaluate_corridor_comparison(corridor_key, departure_hour=h, weather=weather, surface=surface)
            h_safety = h_comp["routes"]["primary"]["overall_safety_score"]
            timeline.append({
                "hour": h,
                "time_str": f"{h:02d}:00",
                "safety_score": h_safety,
                "risk_score": round(100.0 - h_safety, 1)
            })
        p_res["hourly_timeline"] = timeline
        return p_res

    def get_live_navigation_ahead_radar(self, corridor_key, current_waypoint_idx=2, current_speed=85, weather="Clear"):
        """
        Simulates active live vehicle HUD (Google Maps style ahead radar).
        Calculates distance countdown to nearest upcoming blackspot, flood point, or speed hazard.
        """
        corridor = POPULAR_CORRIDORS.get(corridor_key)
        if not corridor:
            return None
            
        primary_route = corridor["routes"]["primary"]
        waypoints = primary_route["waypoints"]
        
        if current_waypoint_idx >= len(waypoints):
            current_waypoint_idx = len(waypoints) - 1
            
        current_wp = waypoints[current_waypoint_idx]
        speed_limit = current_wp.get("speed_limit", 80)
        is_overspeeding = current_speed > speed_limit
        speed_delta = max(0, current_speed - speed_limit)
        
        # Scan ahead for upcoming blackspots in next waypoints
        upcoming_hazards = []
        running_dist_km = 0.0
        
        for idx in range(current_waypoint_idx, len(waypoints)):
            wp = waypoints[idx]
            if idx > current_waypoint_idx:
                prev_wp = waypoints[idx - 1]
                running_dist_km += haversine_km(prev_wp["lat"], prev_wp["lon"], wp["lat"], wp["lon"])
                
            # Check blackspots
            for _, spot in self.clusters_df.iterrows():
                dist_to_spot = haversine_km(wp["lat"], wp["lon"], spot["latitude"], spot["longitude"])
                if dist_to_spot <= 2.5:
                    total_dist_ahead_meters = int((running_dist_km + dist_to_spot) * 1000)
                    upcoming_hazards.append({
                        "hazard_type": "MoRTH Accident Blackspot",
                        "title": spot["blackspot_name"],
                        "distance_meters": total_dist_ahead_meters,
                        "distance_display": f"{total_dist_ahead_meters}m" if total_dist_ahead_meters < 1000 else f"{total_dist_ahead_meters / 1000.0:.1f} km",
                        "severity_tier": spot["priority_tier"],
                        "fatalities": spot["total_fatalities"],
                        "cause": spot["primary_cause"],
                        "urgency": "IMMEDIATE" if total_dist_ahead_meters < 800 else "UPCOMING",
                        "color": "#ef4444" if spot["priority_code"] == "P1" else "#f97316",
                        "recommended_speed": 50 if "Curve" in spot["primary_cause"] else 60
                    })
                    
            # Check disaster hazards
            disasters = self.disaster_engine.detect_hazards_near_point(wp["lat"], wp["lon"], radius_km=5.0, weather=weather)
            for d in disasters:
                total_dist_ahead_meters = int((running_dist_km + d["distance_km"]) * 1000)
                upcoming_hazards.append({
                    "hazard_type": f"Disaster: {d['category']}",
                    "title": d["name"],
                    "distance_meters": total_dist_ahead_meters,
                    "distance_display": f"{total_dist_ahead_meters}m" if total_dist_ahead_meters < 1000 else f"{total_dist_ahead_meters / 1000.0:.1f} km",
                    "severity_tier": d["current_severity"],
                    "cause": d["warning_message"],
                    "urgency": "IMMEDIATE" if total_dist_ahead_meters < 800 else "UPCOMING",
                    "color": "#38bdf8" if d["category"] == "Flood" else "#a855f7",
                    "recommended_speed": d.get("safe_speed_limit_kmh", 40)
                })

        upcoming_hazards.sort(key=lambda x: x["distance_meters"])
        nearest_hazard = upcoming_hazards[0] if upcoming_hazards else None
        
        # Audio alert text for TTS speech synthesis
        if is_overspeeding:
            voice_alert = f"Warning: Over speed limit! Current speed {current_speed} kilometers per hour. Limit is {speed_limit}. Reduce speed immediately."
        elif nearest_hazard and nearest_hazard["distance_meters"] <= 1200:
            voice_alert = f"Caution! {nearest_hazard['title']} ahead in {nearest_hazard['distance_display']}. {nearest_hazard['cause']}."
        else:
            voice_alert = f"Road condition normal. Current speed limit {speed_limit} kilometers per hour."
            
        return {
            "current_location_name": current_wp["name"],
            "current_lat": current_wp["lat"],
            "current_lon": current_wp["lon"],
            "current_speed": current_speed,
            "speed_limit": speed_limit,
            "is_overspeeding": is_overspeeding,
            "speed_delta": speed_delta,
            "nearest_hazard": nearest_hazard,
            "all_upcoming_hazards": upcoming_hazards[:5],
            "voice_alert_text": voice_alert
        }


if __name__ == "__main__":
    evaluator = RouteSafetyEvaluator()
    comp = evaluator.evaluate_corridor_comparison("Mumbai to Pune (Expressway NE-2)", departure_hour=14, weather="Heavy Rain")
    print(f"Corridor: {comp['corridor_name']}")
    print(f"Primary Safety: {comp['routes']['primary']['overall_safety_score']} | Blackspots: {comp['routes']['primary']['total_blackspots_count']}")
    print(f"Alternate Safety: {comp['routes']['alternate_safe']['overall_safety_score']} | Blackspots: {comp['routes']['alternate_safe']['total_blackspots_count']}")
    print(f"Recommendation: {comp['recommendation_reason']}")
    
    radar = evaluator.get_live_navigation_ahead_radar("Mumbai to Pune (Expressway NE-2)", current_waypoint_idx=3, current_speed=95)
    print("\nLive Ahead Radar:")
    print(f"Location: {radar['current_location_name']} | Speed: {radar['current_speed']} (Limit: {radar['speed_limit']})")
    print(f"Nearest Hazard: {radar['nearest_hazard']}")
    print(f"Voice Alert: {radar['voice_alert_text']}")
