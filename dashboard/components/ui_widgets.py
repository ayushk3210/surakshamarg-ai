"""
UI Widgets & Aesthetic Styling Components for SurakshaMarg
100% Original Vector CSS Styling with Dark/Glassmorphic Themes, Driver Navigation HUD, and Speedometer Radar.
"""

import streamlit as st


def load_custom_css():
    """Injects high-contrast, modern glassmorphic styles with driver cockpit theme."""
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    /* App Header Banner */
    .suraksha-header {
        background: linear-gradient(135deg, #090d16 0%, #111827 45%, #0f2b48 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 16px;
        padding: 22px 28px;
        margin-bottom: 22px;
        box-shadow: 0 12px 30px -8px rgba(0, 0, 0, 0.6), 0 0 20px -5px rgba(56, 189, 248, 0.15);
    }
    
    .suraksha-brand {
        display: flex;
        align-items: center;
        gap: 16px;
    }
    
    .suraksha-logo-icon {
        width: 52px;
        height: 52px;
        background: linear-gradient(135deg, #0284c7, #38bdf8);
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 26px;
        box-shadow: 0 8px 16px rgba(2, 132, 199, 0.35);
    }
    
    .suraksha-title {
        font-size: 2.1rem;
        font-weight: 900;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }
    
    .suraksha-tagline {
        color: #94a3b8;
        font-size: 0.95rem;
        font-weight: 500;
        margin-top: 4px;
    }
    
    /* Driver Navigation Cockpit Card */
    .driver-hud-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.95) 0%, rgba(10, 15, 30, 0.98) 100%);
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 18px;
        padding: 22px;
        box-shadow: 0 16px 36px -10px rgba(0, 0, 0, 0.7);
        position: relative;
        overflow: hidden;
    }
    
    .driver-hud-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 3px;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #ef4444);
    }
    
    /* Speedometer Gauge Box */
    .speedometer-box {
        background: rgba(15, 23, 42, 0.85);
        border: 2px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 16px;
        text-align: center;
        box-shadow: inset 0 0 20px rgba(56, 189, 248, 0.08);
    }
    
    .speed-number {
        font-family: 'JetBrains Mono', monospace;
        font-size: 3.2rem;
        font-weight: 800;
        line-height: 1;
        color: #38bdf8;
    }
    
    .speed-unit {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        margin-top: 4px;
    }
    
    .speed-limit-badge {
        display: inline-block;
        width: 44px;
        height: 44px;
        border: 3px solid #ef4444;
        border-radius: 50%;
        background: #ffffff;
        color: #0f172a;
        font-weight: 900;
        font-size: 1.1rem;
        line-height: 38px;
        text-align: center;
        box-shadow: 0 4px 10px rgba(239, 68, 68, 0.35);
    }
    
    /* Ahead Hazard Banner */
    .ahead-hazard-banner {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.18) 0%, rgba(185, 28, 28, 0.28) 100%);
        border: 1px solid #ef4444;
        border-radius: 14px;
        padding: 16px 20px;
        color: #f8fafc;
        animation: pulseHazard 2.5s infinite alternate;
    }
    
    @keyframes pulseHazard {
        0% { box-shadow: 0 0 12px rgba(239, 68, 68, 0.2); }
        100% { box-shadow: 0 0 24px rgba(239, 68, 68, 0.5); }
    }
    
    /* Standard Metric Cards */
    .metric-card {
        background: rgba(17, 24, 39, 0.75);
        backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 16px 20px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.4);
    }
    
    .metric-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 700;
    }
    
    .metric-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.25;
        margin-top: 4px;
    }
    
    .metric-sub {
        font-size: 0.8rem;
        color: #38bdf8;
        margin-top: 4px;
        font-weight: 600;
    }
    
    /* Custom Badges */
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    </style>
    """, unsafe_allow_html=True)


def render_brand_header():
    """Renders the clean, high-tech, copyright-safe brand header."""
    st.markdown("""
    <div class="suraksha-header">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 14px;">
            <div class="suraksha-brand">
                <div class="suraksha-logo-icon">🛡️</div>
                <div>
                    <div class="suraksha-title">SurakshaMarg (सुरक्षा मार्ग)</div>
                    <div class="suraksha-tagline">
                        National Road Safety, Disaster-Resilient GIS & Accident Hotspot Intelligence System
                    </div>
                </div>
            </div>
            <div style="display: flex; align-items: center; gap: 8px;">
                <span class="status-pill" style="background: rgba(56, 189, 248, 0.15); color: #38bdf8; border: 1px solid rgba(56, 189, 248, 0.4);">
                    🛰️ Standalone GIS & ML Core
                </span>
                <span class="status-pill" style="background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4);">
                    🌊 Disaster & Flood Active
                </span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_kpi_card(label, value, subtext="", border_color="#38bdf8", icon="📍"):
    """Renders a responsive KPI card."""
    st.markdown(f"""
    <div class="metric-card" style="border-left: 4px solid {border_color};">
        <div class="metric-label">{icon} {label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub" style="color: {border_color};">{subtext}</div>
    </div>
    """, unsafe_allow_html=True)


def render_driver_speed_cockpit(current_speed, speed_limit, is_overspeeding, speed_delta):
    """Renders high-contrast driver cockpit speedometer and radar alert."""
    speed_color = "#ef4444" if is_overspeeding else "#10b981"
    status_text = f"🚨 OVERSPEEDING (+{speed_delta} km/h)" if is_overspeeding else "✅ SPEED COMPLIANT"
    
    st.markdown(f"""
    <div class="speedometer-box" style="border-color: {speed_color};">
        <div style="display: flex; justify-content: space-around; align-items: center;">
            <div>
                <div class="speed-number" style="color: {speed_color};">{current_speed}</div>
                <div class="speed-unit">KM / H (CURRENT SPEED)</div>
            </div>
            <div style="text-align: center;">
                <div class="speed-limit-badge">{speed_limit}</div>
                <div style="font-size: 0.72rem; color: #94a3b8; margin-top: 4px; font-weight: 700;">SPEED LIMIT</div>
            </div>
        </div>
        <div style="margin-top: 10px; padding: 6px; border-radius: 8px; background: rgba(255,255,255,0.06); font-size: 0.85rem; font-weight: 800; color: {speed_color};">
            {status_text}
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_ahead_radar_card(hazard):
    """Renders upcoming Google Maps / Waze style hazard alert banner."""
    if not hazard:
        st.markdown("""
        <div style="background: rgba(16, 185, 129, 0.12); border: 1px solid #10b981; border-radius: 14px; padding: 18px; color: #a7f3d0;">
            <b style="font-size: 1.1rem;">🟢 Road Clear Ahead</b>
            <div style="font-size: 0.85rem; margin-top: 4px;">No critical blackspots or disaster alerts detected in next 2 kilometers. Maintain safe following gap.</div>
        </div>
        """, unsafe_allow_html=True)
        return
        
    h_type = hazard["hazard_type"]
    title = hazard["title"]
    dist = hazard["distance_display"]
    cause = hazard["cause"]
    rec_speed = hazard.get("recommended_speed", 50)
    color = hazard.get("color", "#ef4444")
    
    st.markdown(f"""
    <div class="ahead-hazard-banner" style="border-color: {color};">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap;">
            <div>
                <span class="status-pill" style="background: {color}; color: #ffffff; margin-bottom: 6px;">
                    ⚠️ {h_type.upper()} AHEAD
                </span>
                <div style="font-size: 1.4rem; font-weight: 900; color: #ffffff; margin: 4px 0;">
                    {title}
                </div>
                <div style="font-size: 0.9rem; color: #e2e8f0;">
                    {cause}
                </div>
            </div>
            <div style="text-align: right; margin-top: 6px;">
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 2.2rem; font-weight: 900; color: #ffffff;">
                    {dist}
                </div>
                <div style="font-size: 0.8rem; font-weight: 700; color: #fecaca; background: rgba(0,0,0,0.3); padding: 3px 8px; border-radius: 6px;">
                    Advisory: Max {rec_speed} km/h
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
