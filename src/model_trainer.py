"""
Machine Learning Model Trainer & Evaluation Pipeline for SurakshaMarg AI
Trains and benchmarks multiple ML models (XGBoost, Random Forest, Gradient Boosting)
for risk score regression and multi-class severity prediction.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, mean_absolute_error, r2_score
import xgboost as xgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_processor import RoadSafetyDataProcessor


class RoadSafetyModelTrainer:
    def __init__(self, models_dir=None):
        if models_dir is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(base_dir, "models")
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)
        self.processor = RoadSafetyDataProcessor()
        self.best_classifier = None
        self.best_regressor = None
        self.metrics = {}

    def train_and_benchmark(self):
        """Trains multiple ML models and benchmarks accuracy, F1, and MAE."""
        print("Loading and preprocessing data...")
        X_train, X_test, y_train, y_test, risk_train, risk_test, df_processed = self.processor.get_train_test_splits()
        
        target_classes = self.processor.target_encoder.classes_
        print(f"Target Severity Classes: {list(target_classes)}")
        print(f"Feature count: {X_train.shape[1]}")
        
        # 1. Classification Models
        classifiers = {
            "RandomForest": RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42, n_jobs=-1),
            "XGBoost": xgb.XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.08, random_state=42, eval_metric='mlogloss'),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
        }
        
        clf_results = {}
        best_clf_f1 = -1
        best_clf_name = None
        
        for name, clf in classifiers.items():
            print(f"Training Classifier: {name}...")
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
            
            clf_results[name] = {
                "accuracy": round(float(acc), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1_score": round(float(f1), 4)
            }
            print(f" -> {name} Result: Acc={acc:.4f}, F1={f1:.4f}")
            
            if f1 > best_clf_f1:
                best_clf_f1 = f1
                best_clf_name = name
                self.best_classifier = clf
                
        # 2. Risk Score Regressor (Continuous 0-100 Score)
        print("Training Risk Score Regressor...")
        regressor = xgb.XGBRegressor(n_estimators=150, max_depth=6, learning_rate=0.06, random_state=42)
        regressor.fit(X_train, risk_train)
        risk_pred = regressor.predict(X_test)
        
        mae = mean_absolute_error(risk_test, risk_pred)
        r2 = r2_score(risk_test, risk_pred)
        print(f"Regressor Result: MAE={mae:.2f}, R2={r2:.4f}")
        self.best_regressor = regressor
        
        # 3. Feature Importance Analysis
        if hasattr(self.best_classifier, "feature_importances_"):
            importances = self.best_classifier.feature_importances_
            feature_imp_df = pd.DataFrame({
                'feature': self.processor.feature_names,
                'importance': importances
            }).sort_values(by='importance', ascending=False)
            top_features = feature_imp_df.head(10).to_dict(orient='records')
        else:
            top_features = []
            
        self.metrics = {
            "best_classifier": best_clf_name,
            "classifier_benchmarks": clf_results,
            "regressor_metrics": {
                "model": "XGBoostRegressor",
                "mae": round(float(mae), 3),
                "r2_score": round(float(r2), 4)
            },
            "top_risk_features": top_features,
            "classes": list(target_classes)
        }
        
        # Save pipeline and artifacts
        self.save_artifacts()
        return self.metrics

    def save_artifacts(self):
        """Persists trained models and encoders."""
        pipeline_path = os.path.join(self.models_dir, "risk_model_pipeline.joblib")
        preprocessor_path = os.path.join(self.models_dir, "preprocessors.joblib")
        metrics_path = os.path.join(self.models_dir, "model_metrics.json")
        
        pipeline_data = {
            "classifier": self.best_classifier,
            "regressor": self.best_regressor,
            "feature_names": self.processor.feature_names,
            "classes": self.processor.target_encoder.classes_
        }
        
        joblib.dump(pipeline_data, pipeline_path)
        joblib.dump({
            "label_encoders": self.processor.label_encoders,
            "target_encoder": self.processor.target_encoder,
            "feature_names": self.processor.feature_names
        }, preprocessor_path)
        
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
            
        print(f"Artifacts successfully saved to: {self.models_dir}")


if __name__ == "__main__":
    trainer = RoadSafetyModelTrainer()
    metrics = trainer.train_and_benchmark()
    print("\nTraining & Benchmarking Complete! Metrics Summary:")
    print(json.dumps(metrics, indent=2))
