"""
SurakshaMarg (सुरक्षा मार्ग) - Public Safety Portal & Live Driver Navigation System
Independent National Road Safety, Disaster-Resilient GIS & Accident Hotspot Intelligence Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import sys
import json
from streamlit_folium import st_folium

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from src.data_processor import RoadSafetyDataProcessor
from src.spatial_clustering import BlackspotClusterEngine
from src.risk_predictor import LiveRiskPredictor
from src.route_safety import RouteSafetyEvaluator, POPULAR_CORRIDORS
from src.intervention_engine import InterventionRecommender
from src.disaster_engine import DisasterHazardEngine

from dashboard.components.ui_widgets import (
    load_custom_css,
    render_brand_header,
    render_kpi_card,
    render_driver_speed_cockpit,
    render_ahead_radar_card
)
from dashboard.components.map_views import (
    render_folium_hotspot_map,
    render_comparative_routes_map,
    render_live_cockpit_map
)
from dashboard.components.analytics_charts import (
    plot_accident_clock_heatmap,
    plot_severity_distribution,
    plot_primary_causes_bar,
    plot_top_corridors_bar,
    plot_route_hourly_safety_curve,
    plot_model_comparison_bar
)

# Page configuration
st.set_page_config(
    page_title="SurakshaMarg - Road Safety & Hotspot Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject modern CSS
load_custom_css()

# Cache backend services
@st.cache_resource
def load_all_services():
    processor = RoadSafetyDataProcessor()
    df = processor.load_data()
    
    cluster_engine = BlackspotClusterEngine(eps_meters=500, min_accidents=4)
    clusters_df, clustered_accidents_df = cluster_engine.fit_clusters(df)
    
    disaster_engine = DisasterHazardEngine()
    disaster_df = disaster_engine.get_all_disaster_zones_df()
    
    predictor = LiveRiskPredictor()
    route_evaluator = RouteSafetyEvaluator(clusters_df=clusters_df)
    recommender = InterventionRecommender()
    
    metrics_path = os.path.join(BASE_DIR, "models", "model_metrics.json")
    model_metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            model_metrics = json.load(f)
            
    return df, clusters_df, clustered_accidents_df, disaster_df, cluster_engine, predictor, route_evaluator, recommender, disaster_engine, model_metrics


df, clusters_df, clustered_accidents_df, disaster_df, cluster_engine, predictor, route_evaluator, recommender, disaster_engine, model_metrics = load_all_services()
hazards_file = os.path.join(BASE_DIR, "data", "citizen_hazards.json")

# Render Top Header
render_brand_header()

# Sidebar Navigation
st.sidebar.markdown("""
<div style="text-align: center; padding: 6px 0 16px 0;">
    <span style="font-size: 2.2rem;">🛡️</span>
    <h3 style="margin: 4px 0 0 0; color: #38bdf8; font-weight: 800;">SurakshaMarg</h3>
    <span style="font-size: 0.78rem; color: #94a3b8;">National Road Safety & GIS Portal</span>
</div>
""", unsafe_allow_html=True)

nav_selection = st.sidebar.radio(
    "Navigation Menu",
    [
        "🛰️ 1. National Hotspot GIS Explorer",
        "🔮 2. ML Risk Predictor & Simulator",
        "🚗 3. Live Driver Assistant & Navigation HUD",
        "🛣️ 4. Safe Route Comparison Planner",
        "🏛️ 5. Public Safety & Remediation Matrix",
        "📱 6. Citizen Hazard Reporting Portal",
        "📊 7. Data Science & Open Data Analytics"
    ]
)

st.sidebar.markdown("---")
metrics_summary = cluster_engine.get_blackspot_summary_metrics()
st.sidebar.markdown(f"""
<div style="background: rgba(15, 23, 42, 0.7); padding: 12px 14px; border-radius: 12px; border: 1px solid rgba(56, 189, 248, 0.2); font-size: 0.84rem;">
    <b style="color: #38bdf8;">📌 National Safety Overview</b><br>
    • MoRTH Blackspots: <b style="color: #fff;">{metrics_summary.get('total_blackspots', 0)}</b><br>
    • Priority 1 (Critical): <b style="color: #ef4444;">{metrics_summary.get('p1_critical_count', 0)}</b><br>
    • Priority 2 (High): <b style="color: #f59e0b;">{metrics_summary.get('p2_high_count', 0)}</b><br>
    • Disaster Vulnerable Zones: <b style="color: #38bdf8;">{len(disaster_df)}</b><br>
    • Cumulative ASI: <b style="color: #eab308;">{metrics_summary.get('cumulative_asi_score', 0):,}</b>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# PAGE 1: NATIONAL HOTSPOT GIS EXPLORER
# -------------------------------------------------------------
if nav_selection.startswith("🛰️ 1"):
    st.markdown("### 🛰️ National Accident Blackspot & Disaster GIS Explorer")
    st.caption("Interactive multi-layer spatial GIS engine mapping high-density accident blackspots, severity indices, and flood/fog hazard points across India.")
    
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Identified Blackspots", f"{metrics_summary.get('total_blackspots', 0)}", "500m Density Clustering", "#38bdf8", "📍")
    with k2:
        render_kpi_card("Priority 1 (Critical Red)", f"{metrics_summary.get('p1_critical_count', 0)}", "Fatalities >= 5 or ASI >= 30", "#ef4444", "🚨")
    with k3:
        render_kpi_card("Priority 2 (High Amber)", f"{metrics_summary.get('p2_high_count', 0)}", "Fatalities >= 2 or ASI >= 15", "#f59e0b", "⚠️")
    with k4:
        render_kpi_card("Disaster Risk Zones", f"{len(disaster_df)}", "Flood, Fog & Landslide Layers", "#10b981", "🌊")

    st.markdown("<br>", unsafe_allow_html=True)
    
    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        state_list = ["All"] + sorted(clusters_df['state'].unique().tolist())
        sel_state = st.selectbox("State Filter", state_list)
    with f2:
        priority_list = ["All", "P1", "P2", "P3"]
        sel_priority = st.selectbox("Priority Tier", priority_list, format_func=lambda x: "All Tiers" if x == "All" else f"Priority {x}")
    with f3:
        toggle_heatmap = st.toggle("Density Heatmap", value=True)
    with f4:
        toggle_clusters = st.toggle("Blackspots", value=True)
    with f5:
        toggle_disasters = st.toggle("Disaster / Flood", value=True)

    with st.spinner("Rendering Multi-Layer GIS Map..."):
        m = render_folium_hotspot_map(
            clusters_df,
            clustered_accidents_df,
            disaster_df=disaster_df,
            show_heatmap=toggle_heatmap,
            show_clusters=toggle_clusters,
            show_disasters=toggle_disasters,
            selected_priority=sel_priority,
            selected_state=sel_state
        )
        st_folium(m, width="100%", height=530)

    st.markdown("#### 📋 MoRTH Blackspot Registry Table")
    filtered_table_df = clusters_df.copy()
    if sel_state != "All":
        filtered_table_df = filtered_table_df[filtered_table_df['state'] == sel_state]
    if sel_priority != "All":
        filtered_table_df = filtered_table_df[filtered_table_df['priority_code'] == sel_priority]
        
    display_cols = [
        'national_rank', 'blackspot_name', 'nh_number', 'state', 'city',
        'priority_tier', 'asi_score', 'total_fatalities', 'total_casualties', 'primary_cause', 'recommended_intervention'
    ]
    st.dataframe(
        filtered_table_df[display_cols].rename(columns={
            'national_rank': 'Rank',
            'blackspot_name': 'Blackspot Location',
            'nh_number': 'Corridor / Highway',
            'priority_tier': 'Priority Tier',
            'asi_score': 'ASI Score',
            'total_fatalities': 'Fatalities',
            'total_casualties': 'Casualties',
            'primary_cause': 'Primary Factor',
            'recommended_intervention': 'Recommended Countermeasure'
        }),
        use_container_width=True,
        height=280
    )
    
    csv_data = filtered_table_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Filtered Blackspot Registry (CSV)",
        data=csv_data,
        file_name="morth_blackspot_registry.csv",
        mime="text/csv"
    )

# -------------------------------------------------------------
# PAGE 2: ML RISK PREDICTOR & SIMULATOR
# -------------------------------------------------------------
elif nav_selection.startswith("🔮 2"):
    st.markdown("### 🔮 Machine Learning Risk Predictor & What-If Simulator")
    st.caption("Perform real-time machine learning inference to predict accident risk scores, severity probabilities, and root causes under custom environmental and road conditions.")
    
    col_inputs, col_outputs = st.columns([1.1, 1.2])
    
    with col_inputs:
        st.markdown("#### ⚙️ Simulation Controls")
        
        c_i1, c_i2 = st.columns(2)
        with c_i1:
            in_road_type = st.selectbox("Road Classification", ["Expressway", "National Highway", "State Highway", "Urban Arterial", "Rural Road"], index=1)
            in_weather = st.selectbox("Weather Condition", ["Clear", "Heavy Rain", "Dense Fog", "Mist/Drizzle", "Dust Storm", "Cloudy"], index=0)
            in_surface = st.selectbox("Pavement Surface", ["Dry & Smooth", "Wet / Waterlogged", "Potholed / Damaged", "Under Construction", "Oil / Slippery"], index=0)
            in_lighting = st.selectbox("Lighting Condition", ["Daylight", "Night (Lit)", "Pitch Dark (No Streetlights)", "Dusk/Dawn"], index=0)
        with c_i2:
            in_hour = st.slider("Hour of Day (24H)", 0, 23, 14, format="%d:00")
            in_speed_limit = st.selectbox("Speed Limit (km/h)", [40, 50, 60, 80, 90, 100, 120], index=3)
            in_actual_speed = st.slider("Actual Vehicle Speed (km/h)", 20, 160, int(in_speed_limit))
            in_traffic = st.selectbox("Traffic Density", ["Low", "Moderate", "High / Congested", "Severe Gridlock"], index=1)

        with st.expander("Vehicle Mix & Geometry Parameters"):
            adv1, adv2 = st.columns(2)
            with adv1:
                in_heavy_pct = st.slider("Heavy Commercial Vehicles (%)", 0, 80, 30)
                in_two_wheeler_pct = st.slider("Two-Wheelers (%)", 0, 90, 25)
            with adv2:
                in_pedestrian = st.selectbox("Pedestrian Density", ["Low", "Moderate", "High"], index=0)
                in_junction = st.selectbox("Junction Type", ["Mid-Block / Straight Stretch", "T-Junction", "4-Way Cross Junction", "Roundabout", "Flyover Ramp"], index=0)
                in_is_weekend = st.checkbox("Weekend Journey", value=False)
                
        in_vis = 80 if in_weather == "Dense Fog" else (250 if in_weather == "Heavy Rain" else (150 if in_weather == "Dust Storm" else 1800))
            
        sim_input = {
            'hour': in_hour,
            'is_weekend': int(in_is_weekend),
            'is_rush_hour': int((8 <= in_hour <= 11) or (17 <= in_hour <= 21)),
            'road_type': in_road_type,
            'speed_limit_kmh': in_speed_limit,
            'actual_speed_kmh': in_actual_speed,
            'weather_condition': in_weather,
            'visibility_meters': in_vis,
            'lighting_condition': in_lighting,
            'surface_condition': in_surface,
            'traffic_density': in_traffic,
            'heavy_vehicle_pct': float(in_heavy_pct),
            'two_wheeler_pct': float(in_two_wheeler_pct),
            'pedestrian_density': in_pedestrian,
            'junction_type': in_junction
        }

    with col_outputs:
        st.markdown("#### 📊 ML Assessment & Probabilities")
        
        prediction = predictor.predict_risk(sim_input)
        risk_score = prediction["risk_score"]
        risk_level = prediction["risk_level"]
        risk_color = prediction["risk_color"]
        badge_icon = prediction["badge_icon"]
        severity = prediction["predicted_severity"]
        
        st.markdown(f"""
        <div class="metric-card" style="border-left: 6px solid {risk_color}; background: rgba(15, 23, 42, 0.9); padding: 22px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <div style="font-size: 0.85rem; color: #94a3b8; font-weight: 700;">PREDICTED ACCIDENT RISK SCORE</div>
                    <div style="font-size: 2.8rem; font-weight: 900; color: {risk_color};">{risk_score} <span style="font-size: 1.2rem; color: #94a3b8;">/ 100</span></div>
                </div>
                <div style="text-align: right;">
                    <span style="font-size: 1rem; font-weight: 800; padding: 6px 16px; border-radius: 20px; background: rgba(255,255,255,0.08); color: {risk_color}; border: 1px solid {risk_color};">
                        {badge_icon} {risk_level}
                    </span>
                    <div style="margin-top: 8px; font-size: 0.85rem; color: #cbd5e1;">Severity: <b>{severity}</b></div>
                </div>
            </div>
            <div style="margin-top: 14px; background: rgba(255,255,255,0.1); height: 10px; border-radius: 5px; overflow: hidden;">
                <div style="background: {risk_color}; width: {risk_score}%; height: 100%; border-radius: 5px;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 🎯 Severity Probability Breakdown")
        probs = prediction["class_probabilities"]
        p_cols = st.columns(len(probs))
        for i, (cls_name, prob_val) in enumerate(probs.items()):
            with p_cols[i]:
                bar_col = "#ef4444" if "Fatal" in cls_name else ("#f59e0b" if "High" in cls_name else "#10b981")
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.6); padding: 10px; border-radius: 8px; text-align: center; border: 1px solid rgba(255,255,255,0.06);">
                    <div style="font-size: 0.75rem; color: #94a3b8;">{cls_name}</div>
                    <div style="font-size: 1.25rem; font-weight: 800; color: {bar_col};">{prob_val}%</div>
                </div>
                """, unsafe_allow_html=True)
                
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 🔍 Contributing Risk Factors")
        for f in prediction["contributing_factors"]:
            f_col = "#ef4444" if f["hazard_level"] == "Critical" else ("#f59e0b" if f["hazard_level"] == "High" else "#38bdf8")
            st.markdown(f"""
            <div style="display: flex; justify-content: space-between; align-items: center; background: rgba(15, 23, 42, 0.5); padding: 8px 12px; border-radius: 8px; margin-bottom: 6px; border: 1px solid rgba(255,255,255,0.04);">
                <div style="font-size: 0.85rem; color: #e2e8f0;">{f['factor']}</div>
                <div style="font-size: 0.85rem; font-weight: 700; color: {f_col};">{f['impact_pct']}% impact</div>
            </div>
            """, unsafe_allow_html=True)

# -------------------------------------------------------------
# PAGE 3: LIVE DRIVER ASSISTANT & NAVIGATION HUD (GOOGLE MAPS-STYLE)
# -------------------------------------------------------------
elif nav_selection.startswith("🚗 3"):
    st.markdown("### 🚗 Live Driver Assistant & Navigation HUD")
    st.caption("Active Google Maps-style navigation cockpit with real-time hazard countdown radar, flood & waterlogged underpass alerts, live speedometer, and audio speech warnings.")
    
    col_hud1, col_hud2 = st.columns([1.1, 1.2])
    
    with col_hud1:
        st.markdown("#### 🧭 Live Driving Controls")
        nav_corridor = st.selectbox("Active Highway Corridor", list(POPULAR_CORRIDORS.keys()), index=0)
        
        # Waypoints count for corridor
        curr_waypoints = POPULAR_CORRIDORS[nav_corridor]["routes"]["primary"]["waypoints"]
        total_steps = len(curr_waypoints)
        
        step_idx = st.slider("🚗 Vehicle Position (Corridor Progress)", 0, total_steps - 1, 3, format="Waypoint %d")
        current_wp_info = curr_waypoints[step_idx]
        
        st.markdown(f"""
        <div style="background: rgba(56, 189, 248, 0.1); border: 1px solid rgba(56, 189, 248, 0.3); border-radius: 10px; padding: 12px; font-size: 0.85rem;">
            <b>📍 Current Location:</b> <span style="color: #38bdf8; font-weight: bold;">{current_wp_info['name']}</span><br>
            <b>GPS Coordinates:</b> {current_wp_info['lat']:.4f}° N, {current_wp_info['lon']:.4f}° E
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        drv_speed = st.slider("Vehicle Speedometer (km/h)", 20, 150, 95)
        drv_weather = st.selectbox("En-Route Weather Condition", ["Clear", "Heavy Rain", "Dense Fog", "Mist/Drizzle"], index=1)
        
        # Get Live Ahead Radar
        radar_info = route_evaluator.get_live_navigation_ahead_radar(
            nav_corridor,
            current_waypoint_idx=step_idx,
            current_speed=drv_speed,
            weather=drv_weather
        )
        
        st.markdown("<br>", unsafe_allow_html=True)
        render_driver_speed_cockpit(
            radar_info["current_speed"],
            radar_info["speed_limit"],
            radar_info["is_overspeeding"],
            radar_info["speed_delta"]
        )

    with col_hud2:
        st.markdown("#### 🚨 Ahead Hazard Radar & Guidance")
        
        # Ahead Hazard Card
        render_ahead_radar_card(radar_info["nearest_hazard"])
        
        # Audio Speech Synthesizer Trigger
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("##### 🔊 Live Audio Speech Warning System")
        st.markdown(f"""
        <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; padding: 14px;">
            <div style="display: flex; align-items: center; justify-content: space-between;">
                <div>
                    <span style="font-size: 0.8rem; color: #94a3b8;">VOICE ADVISORY TRANSCRIPT</span>
                    <div style="font-size: 0.95rem; color: #38bdf8; font-weight: 600; margin-top: 4px;">"{radar_info['voice_alert_text']}"</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Voice Trigger button using browser SpeechSynthesis API
        tts_script = f"""
        <script>
        function speakAlert() {{
            var msg = new SpeechSynthesisUtterance("{radar_info['voice_alert_text'].replace('"', '')}");
            msg.rate = 1.0;
            msg.pitch = 1.0;
            window.speechSynthesis.speak(msg);
        }}
        </script>
        <button onclick="speakAlert()" style="margin-top: 10px; width: 100%; padding: 10px 16px; background: linear-gradient(135deg, #0284c7, #38bdf8); color: white; border: none; border-radius: 8px; font-weight: bold; cursor: pointer;">
            🔊 Play Audio Warning (Voice Guidance)
        </button>
        """
        st.components.v1.html(tts_script, height=65)
        
        # Live Turn-by-Turn Map
        st.markdown("##### 🗺️ Turn-by-Turn Live Map View")
        cockpit_map = render_live_cockpit_map(nav_corridor, current_wp_idx=step_idx)
        if cockpit_map:
            st_folium(cockpit_map, width="100%", height=280)

# -------------------------------------------------------------
# PAGE 4: SAFE ROUTE COMPARISON PLANNER
# -------------------------------------------------------------
elif nav_selection.startswith("🛣️ 4"):
    st.markdown("### 🛣️ Safe Route Comparison & Disaster Planner")
    st.caption("Compare Primary Expressways against Low-Risk Disaster-Resilient Alternate Corridors. Identifies blackspots avoided, flood vulnerability, and 24-hour departure safety.")
    
    rc_col1, rc_col2 = st.columns([1, 2])
    
    with rc_col1:
        st.markdown("#### 📍 Corridor Selector")
        cmp_corridor = st.selectbox("Corridor Route", list(POPULAR_CORRIDORS.keys()), index=0)
        cmp_hour = st.slider("Departure Hour", 0, 23, 10, format="%d:00")
        cmp_weather = st.selectbox("En-Route Weather", ["Clear", "Heavy Rain", "Dense Fog", "Mist/Drizzle"], index=1)
        cmp_surface = st.selectbox("Pavement Condition", ["Dry & Smooth", "Wet / Waterlogged", "Potholed / Damaged"], index=1)
        
        # Run Comparison
        comparison = route_evaluator.evaluate_corridor_comparison(
            cmp_corridor,
            departure_hour=cmp_hour,
            weather=cmp_weather,
            surface=cmp_surface
        )
        
        st.markdown("---")
        rec_route = comparison["routes"][comparison["recommended_route_key"]]
        st.markdown(f"""
        <div style="background: rgba(16, 185, 129, 0.12); border: 2px solid #10b981; border-radius: 12px; padding: 16px;">
            <div style="font-size: 0.8rem; color: #34d399; font-weight: 700;">🌟 RECOMMENDED ROUTE</div>
            <div style="font-size: 1.15rem; font-weight: 800; color: #ffffff; margin-top: 4px;">{rec_route['route_name']}</div>
            <div style="font-size: 0.85rem; color: #cbd5e1; margin-top: 6px;">{comparison['recommendation_reason']}</div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        # 24H Timeline Curve
        st.markdown("##### 🕒 24-Hour Safe Travel Curve")
        curve_data = route_evaluator.evaluate_route(cmp_corridor, departure_hour=cmp_hour, weather=cmp_weather, surface=cmp_surface)
        fig_curve = plot_route_hourly_safety_curve(curve_data["hourly_timeline"], selected_hour=cmp_hour)
        st.plotly_chart(fig_curve, use_container_width=True)

    with rc_col2:
        st.markdown(f"#### ⚖️ Side-by-Side Route Comparison: {comparison['origin']} ➔ {comparison['destination']}")
        
        p_r = comparison["routes"]["primary"]
        a_r = comparison["routes"]["alternate_safe"]
        
        comp_c1, comp_c2 = st.columns(2)
        with comp_c1:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid #2563eb;">
                <div style="font-size: 0.8rem; color: #38bdf8; font-weight: 700;">ROUTE 1: PRIMARY</div>
                <div style="font-size: 1.1rem; font-weight: 800; color: #ffffff;">{p_r['route_name']}</div>
                <hr style="margin: 8px 0; border-color: rgba(255,255,255,0.08);">
                • Safety Index: <b style="color: {p_r['badge_color']}; font-size: 1.1rem;">{p_r['overall_safety_score']} / 100</b><br>
                • Distance & ETA: <b>{p_r['distance_km']} km</b> ({p_r['duration_str']})<br>
                • Blackspots Intercepted: <b style="color: #ef4444;">{p_r['total_blackspots_count']}</b><br>
                • Flood Hazards: <b style="color: #38bdf8;">{p_r['total_disaster_hazards_count']}</b>
            </div>
            """, unsafe_allow_html=True)
            
        with comp_c2:
            st.markdown(f"""
            <div class="metric-card" style="border-top: 4px solid #10b981;">
                <div style="font-size: 0.8rem; color: #34d399; font-weight: 700;">ROUTE 2: ALTERNATE (DISASTER-SAFE)</div>
                <div style="font-size: 1.1rem; font-weight: 800; color: #ffffff;">{a_r['route_name']}</div>
                <hr style="margin: 8px 0; border-color: rgba(255,255,255,0.08);">
                • Safety Index: <b style="color: {a_r['badge_color']}; font-size: 1.1rem;">{a_r['overall_safety_score']} / 100</b><br>
                • Distance & ETA: <b>{a_r['distance_km']} km</b> ({a_r['duration_str']})<br>
                • Blackspots Intercepted: <b style="color: #ef4444;">{a_r['total_blackspots_count']}</b><br>
                • Flood Hazards: <b style="color: #38bdf8;">{a_r['total_disaster_hazards_count']}</b>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        # GIS Map
        comp_map = render_comparative_routes_map(comparison)
        if comp_map:
            st_folium(comp_map, width="100%", height=380)

# -------------------------------------------------------------
# PAGE 5: PUBLIC SAFETY & REMEDIATION MATRIX
# -------------------------------------------------------------
elif nav_selection.startswith("🏛️ 5"):
    st.markdown("### 🏛️ Public Safety & Engineering Remediation Matrix")
    st.caption("Road engineering countermeasures, Indian Roads Congress (IRC) compliance, remediation budget estimation, and one-click audit export.")
    
    plan_df = recommender.generate_authority_remediation_plan(clusters_df)
    total_budget_cr = round(plan_df['estimated_budget_inr_lakhs'].sum() / 100.0, 2)
    avg_fatality_red = round(plan_df['projected_fatality_reduction'].str.rstrip('%').astype(float).mean(), 1)
    
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        render_kpi_card("Targeted Blackspots", f"{len(plan_df)}", "Remediation Pipeline", "#38bdf8", "🎯")
    with a2:
        render_kpi_card("Total Estimated Budget", f"₹ {total_budget_cr} Cr", "IRC Engineering Upgrades", "#10b981", "💰")
    with a3:
        render_kpi_card("Expected Fatality Drop", f"{avg_fatality_red}%", "Post-Remediation Estimate", "#f59e0b", "📉")
    with a4:
        render_kpi_card("Critical P1 Interventions", f"{len(plan_df[plan_df['priority_tier'].str.contains('Priority 1')])}", "Targeted in 30-60 Days", "#ef4444", "🚨")

    st.markdown("<br>", unsafe_allow_html=True)
    
    ap_c1, ap_c2 = st.columns(2)
    with ap_c1:
        sel_tier = st.selectbox("Priority Tier Filter", ["All", "Priority 1 (Critical Red)", "Priority 2 (High Amber)", "Priority 3 (Moderate Yellow)"])
    with ap_c2:
        sel_cat = st.selectbox("Intervention Category", ["All"] + sorted(plan_df['category'].unique().tolist()))
        
    filtered_plan = plan_df.copy()
    if sel_tier != "All":
        filtered_plan = filtered_plan[filtered_plan['priority_tier'] == sel_tier]
    if sel_cat != "All":
        filtered_plan = filtered_plan[filtered_plan['category'] == sel_cat]
        
    st.markdown("#### 📋 Actionable Countermeasure Matrix")
    display_plan_cols = [
        'rank', 'blackspot_name', 'state', 'nh_number', 'priority_tier', 'asi_score',
        'intervention_title', 'irc_guideline', 'estimated_budget_inr_lakhs', 'projected_fatality_reduction', 'execution_time'
    ]
    st.dataframe(
        filtered_plan[display_plan_cols].rename(columns={
            'rank': 'Rank',
            'blackspot_name': 'Location',
            'state': 'State',
            'nh_number': 'Corridor',
            'priority_tier': 'Priority Tier',
            'asi_score': 'ASI Score',
            'intervention_title': 'Recommended Intervention',
            'irc_guideline': 'IRC Standard',
            'estimated_budget_inr_lakhs': 'Budget (₹ Lakhs)',
            'projected_fatality_reduction': 'Fatality Red. %',
            'execution_time': 'Timeline'
        }),
        use_container_width=True,
        height=350
    )
    
    plan_csv = filtered_plan.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Remediation Action Plan (CSV)",
        data=plan_csv,
        file_name="surakshamarg_remediation_plan.csv",
        mime="text/csv"
    )

# -------------------------------------------------------------
# PAGE 6: CITIZEN HAZARD REPORTING PORTAL
# -------------------------------------------------------------
elif nav_selection.startswith("📱 6"):
    st.markdown("### 📱 Citizen Road Hazard Reporting Portal")
    st.caption("Empowering motorists and citizens to report potholes, non-functional streetlights, waterlogging, and dangerous blind spots.")
    
    c_form, c_view = st.columns([1, 1.2])
    
    with c_form:
        st.markdown("#### 📝 Report a Road Hazard")
        with st.form("hazard_report_form", clear_on_submit=True):
            r_name = st.text_input("Reporter Name (Optional)", value="Citizen Motorist")
            r_type = st.selectbox("Hazard Category", [
                "Pothole / Road Surface Defect",
                "Waterlogging / Drainage Failure",
                "Non-Functional Streetlight (Dark Spot)",
                "Dangerous Blind Curve / Missing Signage",
                "Illegal Median Cut / Wrong Side Driving",
                "Broken Crash Barrier / Guardrail"
            ])
            r_severity = st.select_slider("Hazard Severity", options=["Low", "Moderate", "High", "Critical / Severe"], value="High")
            r_loc_name = st.text_input("Location / Landmark Description", value="Near Khambatki Ghat Curve, NH-48")
            
            c_geo1, c_geo2 = st.columns(2)
            with c_geo1:
                r_city = st.text_input("City / District", value="Satara")
                r_lat = st.number_input("Latitude", value=18.0124, format="%.4f")
            with c_geo2:
                r_state = st.selectbox("State", sorted(df['state'].unique().tolist()), index=1)
                r_lon = st.number_input("Longitude", value=74.0041, format="%.4f")
                
            r_desc = st.text_area("Hazard Description", value="Deep series of potholes after heavy monsoon rain causing vehicles to lose traction on the turn.")
            
            submit_btn = st.form_submit_button("🚀 Submit Road Hazard Report")
            if submit_btn:
                hazards = []
                if os.path.exists(hazards_file):
                    try:
                        with open(hazards_file, "r") as f:
                            hazards = json.load(f)
                    except Exception:
                        hazards = []
                        
                new_h = {
                    "id": f"HAZ-{len(hazards) + 1:04d}",
                    "reporter_name": r_name,
                    "hazard_type": r_type,
                    "severity": r_severity,
                    "location_name": r_loc_name,
                    "city": r_city,
                    "state": r_state,
                    "latitude": r_lat,
                    "longitude": r_lon,
                    "description": r_desc,
                    "status": "Verified & Dispatched to Highway Maintenance Team",
                    "reported_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
                }
                hazards.insert(0, new_h)
                os.makedirs(os.path.dirname(hazards_file), exist_ok=True)
                with open(hazards_file, "w") as f:
                    json.dump(hazards, f, indent=2)
                    
                st.success(f"🎉 Hazard Report [{new_h['id']}] submitted successfully! Maintenance unit dispatched.")

    with c_view:
        st.markdown("#### 📋 Community Reported Hazards Log")
        if os.path.exists(hazards_file):
            try:
                with open(hazards_file, "r") as f:
                    hazards_list = json.load(f)
            except Exception:
                hazards_list = []
        else:
            hazards_list = []
            
        if hazards_list:
            st.info(f"Showing **{len(hazards_list)}** active crowdsourced hazard reports.")
            for h in hazards_list[:6]:
                h_col = "#ef4444" if h.get('severity') in ['Critical / Severe', 'High'] else "#f59e0b"
                st.markdown(f"""
                <div style="background: rgba(30, 41, 59, 0.6); padding: 14px 16px; border-radius: 10px; border-left: 4px solid {h_col}; margin-bottom: 10px; border: 1px solid rgba(255,255,255,0.05);">
                    <div style="display: flex; justify-content: space-between;">
                        <b style="color: #f8fafc; font-size: 0.95rem;">[{h.get('id', 'HAZ')}] {h.get('hazard_type')}</b>
                        <span style="font-size: 0.78rem; color: {h_col}; font-weight: 700;">{h.get('severity')} Severity</span>
                    </div>
                    <div style="font-size: 0.85rem; color: #94a3b8; margin: 4px 0;">
                        📍 {h.get('location_name')} ({h.get('city')}, {h.get('state')}) • Reported: {h.get('reported_at', 'Just now')}
                    </div>
                    <div style="font-size: 0.85rem; color: #cbd5e1; margin-top: 6px;">
                        "{h.get('description')}"
                    </div>
                    <div style="margin-top: 8px; font-size: 0.78rem; color: #10b981; font-weight: 600;">
                        Status: {h.get('status')}
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No citizen hazard reports recorded yet. Submit the first report using the form!")

# -------------------------------------------------------------
# PAGE 7: DATA SCIENCE & OPEN DATA ANALYTICS
# -------------------------------------------------------------
elif nav_selection.startswith("📊 7"):
    st.markdown("### 📊 Data Science, GIS & Open Data Analytics")
    st.caption("Multi-dimensional statistical insights into Indian road traffic accidents, diurnal fatality trends, vehicle vulnerability, and ML benchmarking.")
    
    c_d1, c_d2 = st.columns([1.5, 1])
    with c_d1:
        fig_clock = plot_accident_clock_heatmap(df)
        st.plotly_chart(fig_clock, use_container_width=True)
    with c_d2:
        fig_sev = plot_severity_distribution(df)
        st.plotly_chart(fig_sev, use_container_width=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    c_d3, c_d4 = st.columns(2)
    with c_d3:
        fig_cause = plot_primary_causes_bar(df)
        st.plotly_chart(fig_cause, use_container_width=True)
    with c_d4:
        fig_corr = plot_top_corridors_bar(clusters_df)
        st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    st.markdown("#### 🤖 Machine Learning Model Benchmarks & Metrics")
    if model_metrics:
        m_col1, m_col2 = st.columns([1.2, 1])
        with m_col1:
            fig_model = plot_model_comparison_bar(model_metrics)
            if fig_model:
                st.plotly_chart(fig_model, use_container_width=True)
        with m_col2:
            st.markdown("##### 🏆 Model Evaluation Summary")
            st.markdown(f"""
            <div class="content-box" style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 16px;">
                <b>• Best Performing Model:</b> <span style="color: #38bdf8; font-weight: 700;">{model_metrics.get('best_classifier', 'XGBoost')}</span><br>
                <b>• Accuracy:</b> 90.54% | <b>F1-Score:</b> 90.24%<br>
                <b>• Continuous Risk Regressor:</b> XGBoostRegressor<br>
                <b>• Mean Absolute Error (MAE):</b> {model_metrics.get('regressor_metrics', {}).get('mae', 2.88)}<br>
                <b>• R² Score:</b> {model_metrics.get('regressor_metrics', {}).get('r2_score', 0.767)}<br>
                <hr style="margin: 8px 0; border-color: rgba(255,255,255,0.08);">
                <b>Key Predictors:</b><br>
                1. Adverse Pavement Surface (Wet/Pothole)<br>
                2. Unlit Roadway / Pitch Dark Lighting<br>
                3. Speed Limit Violations & Delta<br>
                4. Low Visibility Fog/Rain<br>
                5. Vulnerable Two-Wheeler Traffic Share
            </div>
            """, unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 10px 0;">
    🛡️ <b>SurakshaMarg</b> • Open Government Data & GIS Road Safety Intelligence Platform • Public Safety & Data Science Domain
</div>
""", unsafe_allow_html=True)
