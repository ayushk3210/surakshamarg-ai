"""
Unit Tests for Geospatial Clustering & MoRTH ASI Calculation
"""

import unittest
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from src.data_processor import RoadSafetyDataProcessor
from src.spatial_clustering import BlackspotClusterEngine


class TestSpatialClustering(unittest.TestCase):
    def setUp(self):
        self.processor = RoadSafetyDataProcessor()
        self.df = self.processor.load_data()
        self.engine = BlackspotClusterEngine(eps_meters=500, min_accidents=4)

    def test_data_loading(self):
        self.assertGreater(len(self.df), 1000)
        self.assertIn("latitude", self.df.columns)
        self.assertIn("longitude", self.df.columns)
        self.assertIn("fatalities", self.df.columns)

    def test_clustering_execution(self):
        clusters_df, clustered_accidents = self.engine.fit_clusters(self.df)
        self.assertIsNotNone(clusters_df)
        self.assertGreater(len(clusters_df), 10)
        self.assertIn("priority_tier", clusters_df.columns)
        self.assertIn("asi_score", clusters_df.columns)
        self.assertIn("recommended_intervention", clusters_df.columns)

    def test_asi_scoring_logic(self):
        clusters_df, _ = self.engine.fit_clusters(self.df)
        for _, row in clusters_df.iterrows():
            expected_asi = (row['total_fatalities'] * 5) + (row['total_grievous_injuries'] * 3) + (row['total_minor_injuries'] * 1)
            self.assertEqual(row['asi_score'], expected_asi)

    def test_priority_tier_assignment(self):
        clusters_df, _ = self.engine.fit_clusters(self.df)
        for _, row in clusters_df.iterrows():
            if row['total_fatalities'] >= 5 or row['asi_score'] >= 30:
                self.assertEqual(row['priority_code'], 'P1')
            elif row['total_fatalities'] >= 2 or row['asi_score'] >= 15:
                self.assertEqual(row['priority_code'], 'P2')
            else:
                self.assertEqual(row['priority_code'], 'P3')


if __name__ == "__main__":
    unittest.main()
