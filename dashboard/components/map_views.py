"""
GIS Map Views & Spatial Rendering Components for SurakshaMarg
Renders multi-layer interactive Folium & PyDeck maps with accident blackspots,
flood/inundation hazard markers, and dual-route comparative navigation.
"""

import folium
from folium import plugins
import pydeck as pdk
import pandas as pd
import numpy as np


def render_folium_hotspot_map(clusters_df, accidents_df, disaster_df=None, show_heatmap=True, show_clusters=True, show_disasters=True, selected_priority="All", selected_state="All"):
    """
    Renders comprehensive interactive GIS map with Blackspots, density heatmap,
    and environmental/flood disaster hazard overlays.
    """
    map_center = [21.5937, 78.9629]
    
    c_df = clusters_df.copy()
    a_df = accidents_df.copy()
    
    if selected_priority != "All":
        c_df = c_df[c_df['priority_code'] == selected_priority]
    if selected_state != "All":
        c_df = c_df[c_df['state'] == selected_state]
        a_df = a_df[a_df['state'] == selected_state]
        if not c_df.empty:
            map_center = [c_df['latitude'].mean(), c_df['longitude'].mean()]
            
    m = folium.Map(
        location=map_center,
        zoom_start=5 if selected_state == "All" else 7,
        tiles="CartoDB dark_matter",
        control_scale=True
    )
    
    # 1. Heatmap Layer (ASI Weighted)
    if show_heatmap and not a_df.empty:
        heat_data = a_df[['latitude', 'longitude', 'accident_severity_index_asi']].values.tolist()
        plugins.HeatMap(
            heat_data,
            name="🔥 Accident Density Heatmap",
            min_opacity=0.35,
            max_zoom=14,
            radius=16,
            blur=14,
            gradient={0.2: '#00f', 0.4: '#0ff', 0.6: '#0f0', 0.8: '#ff0', 1.0: '#f00'}
        ).add_to(m)
        
    # 2. MoRTH Clustered Blackspot Markers
    if show_clusters and not c_df.empty:
        marker_cluster = plugins.MarkerCluster(name="🔴 MoRTH Blackspot Clusters").add_to(m)
        for _, row in c_df.iterrows():
            lat = row['latitude']
            lon = row['longitude']
            name = row['blackspot_name']
            nh = row['nh_number']
            state = row['state']
            fatalities = int(row['total_fatalities'])
            casualties = int(row['total_casualties'])
            accidents = int(row['total_accidents'])
            asi = int(row['asi_score'])
            p_tier = row['priority_tier']
            p_code = row['priority_code']
            color = row['color_hex']
            cause = row['primary_cause']
            rec = row['recommended_intervention']
            
            popup_html = f"""
            <div style="font-family: Arial, sans-serif; width: 280px; padding: 2px;">
                <div style="background-color: {color}; color: white; padding: 6px 10px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 13px;">
                    {p_code} • {name}
                </div>
                <div style="padding: 10px; background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; border-top: none; border-radius: 0 0 6px 6px; font-size: 12px; line-height: 1.5;">
                    <b>Corridor:</b> {nh} ({state})<br>
                    <b>Priority:</b> <span style="color: {color}; font-weight: bold;">{p_tier}</span><br>
                    <hr style="margin: 5px 0; border: 0; border-top: 1px solid #e2e8f0;">
                    <b>MoRTH ASI Score:</b> <span style="font-size: 14px; font-weight: 800; color: #b91c1c;">{asi}</span><br>
                    <b>Incidents:</b> {accidents} | <b>Fatalities:</b> {fatalities}<br>
                    <b>Primary Cause:</b> {cause}<br>
                    <hr style="margin: 5px 0; border: 0; border-top: 1px solid #e2e8f0;">
                    <b>Remediation Countermeasure:</b> <br>
                    <span style="color: #0284c7; font-weight: 600;">{rec}</span>
                </div>
            </div>
            """
            
            folium.CircleMarker(
                location=[lat, lon],
                radius=8 if p_code == "P1" else (6 if p_code == "P2" else 5),
                popup=folium.Popup(popup_html, max_width=300),
                tooltip=f"🔴 {name} ({nh}) - ASI: {asi}",
                color="#ffffff",
                weight=1.5,
                fill=True,
                fill_color=color,
                fill_opacity=0.88
            ).add_to(marker_cluster)
            
    # 3. Environmental Disaster & Flood Warning Points
    if show_disasters and disaster_df is not None and not disaster_df.empty:
        disaster_group = folium.FeatureGroup(name="🌊 Flood, Fog & Disaster Hazards").add_to(m)
        for _, d in disaster_df.iterrows():
            d_icon = "tint" if d["category"] == "Flood" else ("cloud" if d["category"] == "Fog" else "flag")
            d_col = "blue" if d["category"] == "Flood" else ("purple" if d["category"] == "Fog" else "orange")
            
            d_popup = f"""
            <div style="font-family: Arial, sans-serif; width: 260px; padding: 2px;">
                <div style="background-color: #0284c7; color: white; padding: 6px 10px; border-radius: 6px 6px 0 0; font-weight: bold; font-size: 13px;">
                    {d['category']} Hazard: {d['name']}
                </div>
                <div style="padding: 10px; background: #ffffff; color: #0f172a; border: 1px solid #cbd5e1; font-size: 12px; line-height: 1.5;">
                    <b>Location:</b> {d['nh_corridor']} ({d['city']})<br>
                    <b>Hazard:</b> {d['hazard_type']}<br>
                    <b>Safe Advisory Speed:</b> {d.get('safe_speed_limit_kmh', 40)} km/h<br>
                    <hr style="margin: 5px 0;">
                    <span style="color: #b91c1c; font-weight: bold;">{d['warning_message']}</span>
                </div>
            </div>
            """
            
            folium.Marker(
                location=[d['lat'], d['lon']],
                popup=folium.Popup(d_popup, max_width=280),
                tooltip=f"⚠️ {d['category']}: {d['name']}",
                icon=folium.Icon(color=d_col, icon=d_icon, prefix="fa")
            ).add_to(disaster_group)
            
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def render_comparative_routes_map(comparison_data):
    """
    Renders interactive GIS map with dual-route comparison:
    Route 1 (Primary / Expressway) vs Route 2 (Alternate / Safe Bypass).
    """
    routes = comparison_data.get("routes", {})
    if not routes:
        return None
        
    p_route = routes.get("primary", {})
    a_route = routes.get("alternate_safe", {})
    
    p_wps = p_route.get("waypoint_details", [])
    a_wps = a_route.get("waypoint_details", [])
    
    all_lats = [w["latitude"] for w in p_wps] + [w["latitude"] for w in a_wps]
    all_lons = [w["longitude"] for w in p_wps] + [w["longitude"] for w in a_wps]
    
    m = folium.Map(
        location=[np.mean(all_lats), np.mean(all_lons)],
        zoom_start=9,
        tiles="CartoDB positron"
    )
    
    # 1. Draw Primary Route (Blue)
    if p_wps:
        p_coords = [[w["latitude"], w["longitude"]] for w in p_wps]
        folium.PolyLine(
            p_coords,
            color="#2563eb",
            weight=5,
            opacity=0.85,
            tooltip=f"Primary Route: {p_route['route_name']} ({p_route['distance_km']} km)"
        ).add_to(m)
        
    # 2. Draw Alternate Safe Route (Green)
    if a_wps:
        a_coords = [[w["latitude"], w["longitude"]] for w in a_wps]
        folium.PolyLine(
            a_coords,
            color="#10b981",
            weight=5,
            dash_array="8, 6",
            opacity=0.9,
            tooltip=f"Alternate Safe Route: {a_route['route_name']} (Safety: {a_route['overall_safety_score']}/100)"
        ).add_to(m)
        
    # Add Origin / Destination Pins
    if p_wps:
        folium.Marker(
            location=[p_wps[0]["latitude"], p_wps[0]["longitude"]],
            popup=f"<b>Origin:</b> {comparison_data['origin']}",
            tooltip="Origin",
            icon=folium.Icon(color="green", icon="play")
        ).add_to(m)
        
        folium.Marker(
            location=[p_wps[-1]["latitude"], p_wps[-1]["longitude"]],
            popup=f"<b>Destination:</b> {comparison_data['destination']}",
            tooltip="Destination",
            icon=folium.Icon(color="blue", icon="flag")
        ).add_to(m)
        
    # Highlight Blackspots on Routes
    for wp in p_wps:
        if wp["matched_blackspots"]:
            for bs in wp["matched_blackspots"]:
                folium.Circle(
                    location=[wp["latitude"], wp["longitude"]],
                    radius=2000,
                    color="#ef4444",
                    weight=2,
                    fill=True,
                    fill_color="#fee2e2",
                    fill_opacity=0.35,
                    popup=f"<b>Blackspot on Primary Route:</b><br>{bs['name']} (ASI: {bs['asi_score']})"
                ).add_to(m)
                
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def render_live_cockpit_map(corridor_key, current_wp_idx=2):
    """Renders active turn-by-turn driver cockpit map with live simulated car position."""
    from src.route_safety import POPULAR_CORRIDORS
    corridor = POPULAR_CORRIDORS.get(corridor_key)
    if not corridor:
        return None
        
    waypoints = corridor["routes"]["primary"]["waypoints"]
    current_wp = waypoints[min(current_wp_idx, len(waypoints) - 1)]
    
    m = folium.Map(
        location=[current_wp["lat"], current_wp["lon"]],
        zoom_start=11,
        tiles="CartoDB dark_matter"
    )
    
    # Draw corridor Polyline
    coords = [[w["lat"], w["lon"]] for w in waypoints]
    folium.PolyLine(coords, color="#38bdf8", weight=6, opacity=0.7).add_to(m)
    
    # Active vehicle marker with glowing pulse
    folium.CircleMarker(
        location=[current_wp["lat"], current_wp["lon"]],
        radius=14,
        color="#38bdf8",
        weight=4,
        fill=True,
        fill_color="#0284c7",
        fill_opacity=0.9,
        popup="<b>🚗 YOUR VEHICLE</b>",
        tooltip=f"Current Location: {current_wp['name']}"
    ).add_to(m)
    
    # Draw upcoming waypoints
    for idx, wp in enumerate(waypoints):
        if idx > current_wp_idx:
            folium.CircleMarker(
                location=[wp["lat"], wp["lon"]],
                radius=6,
                color="#ffffff",
                weight=1,
                fill=True,
                fill_color="#f59e0b",
                fill_opacity=0.8,
                tooltip=f"Next Stop: {wp['name']}"
            ).add_to(m)
            
    return m
