"""
Spatial Clustering & MoRTH Blackspot Identification Engine
Uses DBSCAN with Haversine metric and MoRTH Accident Severity Index (ASI)
to algorithmically discover, rank, and categorize accident blackspots.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
import os


class BlackspotClusterEngine:
    def __init__(self, eps_meters=500, min_accidents=4):
        """
        eps_meters: MoRTH standard radius for blackspot identification (default 500m)
        min_accidents: Minimum accident threshold within 500m (default 4)
        """
        self.eps_meters = eps_meters
        # Earth radius in kilometers approx 6371.0088
        self.kms_per_radian = 6371.0088
        self.eps_radians = (eps_meters / 1000.0) / self.kms_per_radian
        self.min_accidents = min_accidents
        self.clusters_df = None
        self.clustered_accidents_df = None

    def fit_clusters(self, df):
        """Runs DBSCAN on latitude and longitude coordinates."""
        df_copy = df.copy()
        
        # Convert lat/lon to radians for Haversine distance
        coords = np.radians(df_copy[['latitude', 'longitude']].values)
        
        db = DBSCAN(
            eps=self.eps_radians,
            min_samples=self.min_accidents,
            metric='haversine',
            algorithm='ball_tree'
        )
        
        cluster_labels = db.fit_predict(coords)
        df_copy['dbscan_cluster_id'] = cluster_labels
        self.clustered_accidents_df = df_copy
        
        # Aggregate statistics per blackspot cluster (ignoring noise label -1)
        valid_clusters = df_copy[df_copy['dbscan_cluster_id'] != -1]
        
        cluster_records = []
        for cid, group in valid_clusters.groupby('dbscan_cluster_id'):
            centroid_lat = group['latitude'].mean()
            centroid_lon = group['longitude'].mean()
            total_accidents = len(group)
            total_fatalities = group['fatalities'].sum()
            total_grievous = group['grievous_injuries'].sum()
            total_minor = group['minor_injuries'].sum()
            total_casualties = total_fatalities + total_grievous + total_minor
            
            # MoRTH ASI calculation
            asi_total = (total_fatalities * 5) + (total_grievous * 3) + (total_minor * 1)
            asi_avg = asi_total / total_accidents if total_accidents > 0 else 0
            
            # Primary road type, corridor, and state
            primary_nh = group['nh_number'].mode()[0] if not group['nh_number'].empty else "Unknown"
            primary_state = group['state'].mode()[0] if not group['state'].empty else "Unknown"
            primary_city = group['city'].mode()[0] if not group['city'].empty else "Unknown"
            primary_road_type = group['road_type'].mode()[0] if not group['road_type'].empty else "Unknown"
            primary_cause = group['primary_cause'].mode()[0] if not group['primary_cause'].empty else "Unknown"
            sample_location = group['location_name'].mode()[0] if not group['location_name'].empty else f"Cluster {cid}"
            
            # Priority classification per MoRTH criteria
            if total_fatalities >= 5 or asi_total >= 30:
                priority = "Priority 1 (Critical Red)"
                priority_code = "P1"
                action_urgency = "Immediate Intervention Required within 30 Days"
                color_hex = "#E63946" # Vibrant red
            elif total_fatalities >= 2 or asi_total >= 15:
                priority = "Priority 2 (High Amber)"
                priority_code = "P2"
                action_urgency = "High Priority Engineering Fix within 90 Days"
                color_hex = "#F4A261" # Orange/Amber
            else:
                priority = "Priority 3 (Moderate Yellow)"
                priority_code = "P3"
                action_urgency = "Enforcement & Signage Upgrade"
                color_hex = "#E9C46A" # Yellow
                
            # Countermeasure recommendation
            recommended_intervention = group['recommended_intervention'].mode()[0]
            
            cluster_records.append({
                "cluster_id": int(cid),
                "blackspot_name": sample_location,
                "nh_number": primary_nh,
                "state": primary_state,
                "city": primary_city,
                "road_type": primary_road_type,
                "latitude": round(centroid_lat, 6),
                "longitude": round(centroid_lon, 6),
                "total_accidents": total_accidents,
                "total_fatalities": int(total_fatalities),
                "total_grievous_injuries": int(total_grievous),
                "total_minor_injuries": int(total_minor),
                "total_casualties": int(total_casualties),
                "asi_score": int(asi_total),
                "avg_asi": round(asi_avg, 2),
                "primary_cause": primary_cause,
                "priority_tier": priority,
                "priority_code": priority_code,
                "action_urgency": action_urgency,
                "color_hex": color_hex,
                "recommended_intervention": recommended_intervention
            })
            
        clusters_df = pd.DataFrame(cluster_records)
        if not clusters_df.empty:
            clusters_df = clusters_df.sort_values(by=['asi_score', 'total_fatalities'], ascending=False).reset_index(drop=True)
            clusters_df['national_rank'] = clusters_df.index + 1
            
        self.clusters_df = clusters_df
        return clusters_df, df_copy

    def get_blackspot_summary_metrics(self):
        """Returns high-level KPI metrics for dashboards."""
        if self.clusters_df is None or self.clusters_df.empty:
            return {}
            
        total_blackspots = len(self.clusters_df)
        p1_count = len(self.clusters_df[self.clusters_df['priority_code'] == 'P1'])
        p2_count = len(self.clusters_df[self.clusters_df['priority_code'] == 'P2'])
        p3_count = len(self.clusters_df[self.clusters_df['priority_code'] == 'P3'])
        
        total_fatalities = self.clusters_df['total_fatalities'].sum()
        total_casualties = self.clusters_df['total_casualties'].sum()
        total_asi = self.clusters_df['asi_score'].sum()
        
        return {
            "total_blackspots": total_blackspots,
            "p1_critical_count": p1_count,
            "p2_high_count": p2_count,
            "p3_moderate_count": p3_count,
            "total_fatalities_in_clusters": int(total_fatalities),
            "total_casualties_in_clusters": int(total_casualties),
            "cumulative_asi_score": int(total_asi),
            "top_state_blackspots": self.clusters_df['state'].value_counts().to_dict(),
            "top_corridors": self.clusters_df['nh_number'].value_counts().head(5).to_dict()
        }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_processor import RoadSafetyDataProcessor
    processor = RoadSafetyDataProcessor()
    df = processor.load_data()
    engine = BlackspotClusterEngine(eps_meters=500, min_accidents=4)
    clusters_df, _ = engine.fit_clusters(df)
    print(f"Identified {len(clusters_df)} MoRTH Blackspots across India.")
    print(clusters_df[['national_rank', 'blackspot_name', 'state', 'nh_number', 'asi_score', 'priority_tier']].head(10))
