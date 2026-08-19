"""
Interactive Analytics Charts & Visualizations for SurakshaMarg AI Dashboard
Uses Plotly to render rich, interactive MoRTH accident insights, diurnal patterns, and ML metrics.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np


def plot_accident_clock_heatmap(df):
    """Renders 24-Hour by Day-of-Week Fatality & Incident Heatmap."""
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pivot_df = df.pivot_table(
        index='day_of_week',
        columns='hour',
        values='accident_severity_index_asi',
        aggfunc='sum',
        fill_value=0
    ).reindex(days_order)
    
    fig = px.imshow(
        pivot_df,
        labels=dict(x="Hour of Day (24H)", y="Day of Week", color="Accident Severity (ASI)"),
        x=[f"{h:02d}:00" for h in pivot_df.columns],
        y=pivot_df.index,
        color_continuous_scale="Reds",
        aspect="auto"
    )
    
    fig.update_layout(
        title="<b>India Diurnal Accident Clock (ASI Severity Index by Hour & Day)</b>",
        title_font=dict(size=15, color="#f8fafc"),
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
        height=320
    )
    return fig


def plot_severity_distribution(df):
    """Renders Donut chart of Accident Severity Categories."""
    counts = df['severity_class'].value_counts().reset_index()
    counts.columns = ['Severity', 'Count']
    
    colors = {
        'Fatal / Critical': '#ef4444',
        'High Severity': '#f97316',
        'Moderate Severity': '#eab308',
        'Low / Property Damage': '#10b981'
    }
    color_map = [colors.get(s, '#38bdf8') for s in counts['Severity']]
    
    fig = go.Figure(data=[go.Pie(
        labels=counts['Severity'],
        values=counts['Count'],
        hole=.55,
        marker=dict(colors=color_map),
        textinfo='label+percent',
        insidetextorientation='radial'
    )])
    
    fig.update_layout(
        title="<b>MoRTH Severity Tier Breakdown</b>",
        title_font=dict(size=14, color="#f8fafc"),
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=20, r=20, t=40, b=20),
        height=280
    )
    return fig


def plot_primary_causes_bar(df):
    """Renders horizontal bar chart of top root causes."""
    top_causes = df.groupby('primary_cause').agg(
        total_accidents=('accident_id', 'count'),
        total_fatalities=('fatalities', 'sum')
    ).reset_index().sort_values(by='total_accidents', ascending=True).tail(8)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=top_causes['primary_cause'],
        x=top_causes['total_accidents'],
        name='Total Accidents',
        orientation='h',
        marker=dict(color='#38bdf8')
    ))
    fig.add_trace(go.Bar(
        y=top_causes['primary_cause'],
        x=top_causes['total_fatalities'],
        name='Fatalities',
        orientation='h',
        marker=dict(color='#ef4444')
    ))
    
    fig.update_layout(
        title="<b>Top Contributing Causes & Fatalities</b>",
        title_font=dict(size=14, color="#f8fafc"),
        template="plotly_dark",
        barmode='group',
        margin=dict(l=40, r=20, t=40, b=30),
        height=320,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_top_corridors_bar(clusters_df):
    """Renders top hazardous highway corridors."""
    top_nh = clusters_df.groupby('nh_number').agg(
        blackspots=('cluster_id', 'count'),
        total_fatalities=('total_fatalities', 'sum'),
        total_asi=('asi_score', 'sum')
    ).reset_index().sort_values(by='total_asi', ascending=False).head(7)
    
    fig = px.bar(
        top_nh,
        x='nh_number',
        y='total_asi',
        color='total_fatalities',
        color_continuous_scale='Sunsetdark',
        labels={'nh_number': 'National Highway / Expressway', 'total_asi': 'Cumulative MoRTH ASI Score'},
        title="<b>Top 7 Most Hazardous Corridors by Cumulative ASI</b>"
    )
    fig.update_layout(
        template="plotly_dark",
        margin=dict(l=30, r=20, t=40, b=30),
        height=300
    )
    return fig


def plot_route_hourly_safety_curve(hourly_timeline, selected_hour=10):
    """Renders 24-hour departure safety timeline curve."""
    df_h = pd.DataFrame(hourly_timeline)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_h['time_str'],
        y=df_h['safety_score'],
        mode='lines+markers',
        name='Safety Score',
        line=dict(color='#38bdf8', width=3),
        fill='tozeroy',
        fillcolor='rgba(56, 189, 248, 0.12)'
    ))
    
    # Highlight current selected departure hour
    sel_entry = df_h[df_h['hour'] == selected_hour]
    if not sel_entry.empty:
        fig.add_trace(go.Scatter(
            x=[sel_entry['time_str'].iloc[0]],
            y=[sel_entry['safety_score'].iloc[0]],
            mode='markers',
            name='Selected Departure',
            marker=dict(color='#ef4444', size=14, symbol='diamond')
        ))
        
    fig.update_layout(
        title="<b>24-Hour Departure Window Safety Index (Safe Departure Advisor)</b>",
        title_font=dict(size=14, color="#f8fafc"),
        xaxis_title="Departure Time",
        yaxis_title="Safety Index (0 - 100)",
        template="plotly_dark",
        margin=dict(l=30, r=20, t=40, b=30),
        height=280,
        yaxis=dict(range=[0, 100]),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig


def plot_model_comparison_bar(metrics_dict):
    """Renders ML Model Benchmark Comparison."""
    clf_benchmarks = metrics_dict.get("classifier_benchmarks", {})
    if not clf_benchmarks:
        return None
        
    rows = []
    for model_name, scores in clf_benchmarks.items():
        rows.append({
            "Model": model_name,
            "Accuracy": scores["accuracy"] * 100,
            "F1-Score": scores["f1_score"] * 100,
            "Precision": scores["precision"] * 100
        })
    df_metrics = pd.DataFrame(rows)
    
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_metrics['Model'], y=df_metrics['Accuracy'], name='Accuracy (%)', marker_color='#38bdf8'))
    fig.add_trace(go.Bar(x=df_metrics['Model'], y=df_metrics['F1-Score'], name='F1-Score (%)', marker_color='#818cf8'))
    fig.add_trace(go.Bar(x=df_metrics['Model'], y=df_metrics['Precision'], name='Precision (%)', marker_color='#c084fc'))
    
    fig.update_layout(
        title="<b>ML Classifier Benchmark Performance Comparison</b>",
        title_font=dict(size=14, color="#f8fafc"),
        template="plotly_dark",
        barmode='group',
        margin=dict(l=30, r=20, t=40, b=30),
        height=280,
        yaxis=dict(range=[70, 100]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig
