"""
Data Processor & Feature Engineering for SurakshaMarg AI
Processes MoRTH open government accident records for ML modeling and spatial clustering.
"""

import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

FEATURE_COLUMNS = [
    'hour',
    'is_weekend',
    'is_rush_hour',
    'road_type',
    'speed_limit_kmh',
    'actual_speed_kmh',
    'speed_delta_kmh',
    'weather_condition',
    'visibility_meters',
    'lighting_condition',
    'surface_condition',
    'traffic_density',
    'heavy_vehicle_pct',
    'two_wheeler_pct',
    'pedestrian_density',
    'junction_type'
]

CATEGORICAL_COLUMNS = [
    'road_type',
    'weather_condition',
    'lighting_condition',
    'surface_condition',
    'traffic_density',
    'pedestrian_density',
    'junction_type'
]

NUMERICAL_COLUMNS = [
    'hour',
    'is_weekend',
    'is_rush_hour',
    'speed_limit_kmh',
    'actual_speed_kmh',
    'speed_delta_kmh',
    'visibility_meters',
    'heavy_vehicle_pct',
    'two_wheeler_pct'
]


class RoadSafetyDataProcessor:
    def __init__(self, data_path=None):
        if data_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            data_path = os.path.join(base_dir, "data", "morth_accident_data.csv")
        self.data_path = data_path
        self.label_encoders = {}
        self.target_encoder = None
        self.scaler = StandardScaler()
        self.is_fitted = False

    def load_data(self):
        """Loads MoRTH accident dataset."""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found at: {self.data_path}")
        df = pd.read_csv(self.data_path)
        return df

    def engineer_features(self, df):
        """Creates domain-specific road safety and hazard interaction features."""
        df_copy = df.copy()
        
        # Night driving risk index (00:00 - 05:00)
        df_copy['is_late_night'] = df_copy['hour'].apply(lambda h: 1 if (0 <= h <= 5 or h >= 23) else 0)
        
        # Speed compliance ratio
        df_copy['speed_ratio'] = df_copy['actual_speed_kmh'] / (df_copy['speed_limit_kmh'] + 1e-5)
        
        # Vulnerable road user index (Two-wheelers & Pedestrians)
        ped_weight = df_copy['pedestrian_density'].map({'Low': 1.0, 'Moderate': 1.5, 'High': 2.5}).fillna(1.0)
        df_copy['vulnerable_user_risk'] = (df_copy['two_wheeler_pct'] / 100.0) * ped_weight
        
        # Low visibility indicator
        df_copy['is_low_visibility'] = (df_copy['visibility_meters'] < 200).astype(int)
        
        # Hazardous surface flag
        df_copy['is_adverse_surface'] = df_copy['surface_condition'].isin([
            'Wet / Waterlogged', 'Potholed / Damaged', 'Oil / Slippery'
        ]).astype(int)
        
        return df_copy

    def fit_transform_features(self, df):
        """Fits encoders and transforms training dataset."""
        df_feat = self.engineer_features(df)
        
        # Encode categorical variables
        encoded_cols = []
        for col in CATEGORICAL_COLUMNS:
            le = LabelEncoder()
            # Fit with possible unseen values handling
            df_feat[col] = df_feat[col].astype(str)
            df_feat[f'{col}_enc'] = le.fit_transform(df_feat[col])
            self.label_encoders[col] = le
            encoded_cols.append(f'{col}_enc')
            
        all_features = NUMERICAL_COLUMNS + [
            'is_late_night', 'speed_ratio', 'vulnerable_user_risk',
            'is_low_visibility', 'is_adverse_surface'
        ] + encoded_cols
        
        X = df_feat[all_features]
        
        # Target variable: High-risk binary classification & Multi-class severity
        y_class = df_feat['severity_class']
        self.target_encoder = LabelEncoder()
        y_encoded = self.target_encoder.fit_transform(y_class)
        
        y_risk_score = df_feat['risk_score']
        
        self.feature_names = all_features
        self.is_fitted = True
        
        return X, y_encoded, y_risk_score, df_feat

    def transform_single_input(self, input_dict):
        """Transforms a single dictionary of road/weather/traffic parameters for ML inference."""
        if not self.is_fitted:
            raise ValueError("Processor must be fitted before transforming single inputs.")
            
        df = pd.DataFrame([input_dict])
        
        # Ensure default values if missing
        if 'speed_delta_kmh' not in df.columns:
            act_spd = df['actual_speed_kmh'].iloc[0] if 'actual_speed_kmh' in df.columns else 60
            spd_lmt = df['speed_limit_kmh'].iloc[0] if 'speed_limit_kmh' in df.columns else 60
            df['speed_delta_kmh'] = max(0.0, float(act_spd) - float(spd_lmt))
            
        df_feat = self.engineer_features(df)
        
        # Encode categoricals using fitted encoders
        encoded_cols = []
        for col in CATEGORICAL_COLUMNS:
            le = self.label_encoders.get(col)
            val = str(df_feat[col].iloc[0])
            if le is not None and val in le.classes_:
                df_feat[f'{col}_enc'] = le.transform([val])[0]
            else:
                # Fallback to class 0 if unseen
                df_feat[f'{col}_enc'] = 0
            encoded_cols.append(f'{col}_enc')
            
        X = df_feat[self.feature_names]
        return X

    def get_train_test_splits(self, test_size=0.2, random_state=42):
        """Loads data and provides train/test splits for model evaluation."""
        df = self.load_data()
        X, y_encoded, y_risk, df_processed = self.fit_transform_features(df)
        
        X_train, X_test, y_train, y_test, risk_train, risk_test = train_test_split(
            X, y_encoded, y_risk, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        return X_train, X_test, y_train, y_test, risk_train, risk_test, df_processed
