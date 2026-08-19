# 🛡️ SurakshaMarg (सुरक्षा मार्ग)
### National Road Safety, Disaster-Resilient GIS & Accident Hotspot Intelligence System
**Domain:** Data Science / GIS / Public Safety & Disaster Management

---

## 📌 1. Project Overview & Problem Statement

Road traffic crashes cause over **160,000 fatalities annually in India**. A substantial majority of these tragedies are concentrated along recurring **Accident Blackspots** and high-speed corridors during adverse conditions such as monsoon waterlogging, severe winter fog, night darkness, and speeding.

**SurakshaMarg** is an independent, 100% self-contained road safety and disaster intelligence platform built with **Open Government Data**, geospatial density clustering, machine learning, and environmental hazard modeling.

---

## 🌟 2. Key Highlights & Technical Innovation

- **100% Independent & Self-Contained Architecture**:
  - Requires **zero external paid APIs, no Google Maps API keys, and no third-party subscription tokens**.
  - Built on open-source scientific computing, open GIS standards (Folium, PyDeck, OpenStreetMap vector tiles), and local ML pipelines.
- **Copyright-Safe & Aesthetic Design**:
  - Built with 100% original vector CSS styling, clean typography, dark/glassmorphic responsive dashboard layout, and high-contrast driver cockpit interface.
- **Disaster & Environmental Hazard Intelligence Engine**:
  - Standalone flood inundation, waterlogged subway/underpass, dense radiation fog, and landslide hazard monitoring.
- **Google Maps-Style Live Driver Assistant & Navigation HUD**:
  - Real-time **Hazard Ahead Radar** with dynamic distance countdown to upcoming blackspots and waterlogged underpasses.
  - Live speedometer with speed limit compliance radar and overspeed warning signals.
  - Browser-native **Audio Speech Guidance / Text-to-Speech** hazard alerts.
- **Dual-Route Safety Comparison**:
  - Compares **Primary Expressways** against **Low-Risk Disaster-Resilient Alternate Corridors** with safety score differentials and 24-hour departure advice.
- **Geospatial Density Clustering (DBSCAN + Haversine)**:
  - Discovers 55+ distinct Blackspots within 500m radius and computes MoRTH **Accident Severity Index (ASI)**:
    $$\text{ASI} = (\text{Fatalities} \times 5) + (\text{Grievous Injuries} \times 3) + (\text{Minor Injuries} \times 1)$$
- **Machine Learning Core**:
  - **XGBoost Classifier (90.54% Accuracy, 90.24% F1-Score)** and **XGBoost Regressor (MAE: 2.88)** for real-time risk scores (0–100) and severity prediction with explainable feature attribution.

---

## 🏗️ 3. System Architecture

```mermaid
flowchart TD
    subgraph Data & Disaster Layer
        A1[Open Government Crash Records] --> A4[Integrated Feature Pipeline]
        A2[Flood & Inundation Hazard Data] --> A4
        A3[Weather & Visibility Dynamics] --> A4
    end

    subgraph Analytics & ML Core
        A4 --> B1[DBSCAN Haversine Clustering<br>Accident Severity Index Engine]
        A4 --> B2[Machine Learning Pipeline<br>XGBoost / Random Forest]
        A4 --> B3[Disaster & Flood Risk Engine]
        A4 --> B4[Route Hazard Proximity Evaluator]
    end

    subgraph Unified Application Layer
        B1 & B2 & B3 & B4 --> C1[Interactive Public Web Portal]
        B1 & B2 & B3 & B4 --> C2[Google Maps-Style Live Driver HUD]
        B1 & B2 & B3 & B4 --> C3[Engineering Remediation Decision Matrix]
        B1 & B2 & B3 & B4 --> C4[FastAPI Standalone Microservice]
    end
```

---

## 📂 4. Project Directory Structure

```
surakshamarg-ai/
├── data/
│   ├── generate_morth_data.py          # Generates open government format dataset (6,500+ records)
│   ├── morth_accident_data.csv         # Synthesized Indian road crash dataset
│   └── citizen_hazards.json            # Crowdsourced road hazards log
├── models/
│   ├── risk_model_pipeline.joblib      # Trained ML risk pipeline
│   ├── preprocessors.joblib            # Scalers & Label Encoders
│   └── model_metrics.json              # Benchmark evaluation metrics
├── src/
│   ├── __init__.py
│   ├── data_processor.py               # Feature engineering & transformations
│   ├── spatial_clustering.py           # DBSCAN clustering & ASI calculation
│   ├── disaster_engine.py              # Standalone weather, flood & landslide hazard engine
│   ├── model_trainer.py                # ML pipeline training (XGBoost, RF, GBDT)
│   ├── risk_predictor.py               # Real-time inference & factor attribution
│   ├── route_safety.py                 # Multi-route comparison & driver ahead radar
│   ├── intervention_engine.py          # Road engineering countermeasure recommender
│   └── api.py                          # FastAPI REST API endpoints
├── dashboard/
│   ├── app.py                          # Unified Public Portal & Driver HUD Streamlit app
│   └── components/
│       ├── __init__.py
│       ├── ui_widgets.py               # 100% original vector CSS & driver cockpit cards
│       ├── map_views.py                # Folium & PyDeck comparative GIS maps
│       └── analytics_charts.py         # Plotly accident clock & statistical graphs
├── tests/
│   ├── test_clustering.py              # Unit tests for DBSCAN & ASI
│   ├── test_disaster.py                # Unit tests for flood & disaster engine
│   ├── test_models.py                  # Unit tests for ML inference
│   ├── test_routes.py                  # Unit tests for route safety & driver HUD
│   └── test_api.py                     # Integration tests for REST endpoints
├── run_app.bat                         # One-click dashboard launcher
├── run_api.bat                         # One-click API launcher
├── requirements.txt                    # Python dependencies
└── README.md                           # Documentation & user manual
```

---

## ⚡ 5. Installation & Quickstart

### Step 1: Install Dependencies
```powershell
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
```powershell
python -m unittest discover tests
```
*(All 15 tests pass with 100% success rate)*

### Step 3: Launch the Public Dashboard & Driver HUD
```powershell
python -m streamlit run dashboard/app.py
```
*Or double-click `run_app.bat`.* The platform will open in your browser at `http://localhost:8501`.

### Step 4: Launch the REST API (Optional)
```powershell
python -m uvicorn src.api:app --reload --port 8000
```
*Or double-click `run_api.bat`.* Interactive Swagger documentation is at `http://127.0.0.1:8000/docs`.

---

## 📊 6. Machine Learning Benchmarks

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost Classifier (Best)** | **90.54%** | **90.16%** | **90.54%** | **90.24%** |
| Gradient Boosting | 90.62% | 90.00% | 90.62% | 90.16% |
| Random Forest | 89.54% | 88.55% | 89.54% | 89.04% |
| **XGBoost Regressor (Continuous Risk)** | **MAE: 2.887** | **R²: 0.767** | — | — |

---

## 🛡️ Public Safety & Engineering Guidelines
- **Spatial Clustering**: DBSCAN Haversine distance (\(\epsilon = 500\text{m}\), threshold = 4+ incidents).
- **Accident Severity Index (ASI)**: Weighting: Fatalities × 5, Grievous Injuries × 3, Minor Injuries × 1.
- **Engineering Countermeasures**: Rumble strip speed calming, high-friction curve surfacing, high-mast solar illumination, pedestrian foot-over-bridges, and crash-tested median barriers.
