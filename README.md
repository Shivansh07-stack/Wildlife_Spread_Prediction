# 🔥 Wildfire Spread Predictor
### AI-powered fire spread risk prediction using Satellite Imagery & Weather Data

---

## 📌 Overview

Wildfires are one of the most destructive natural disasters, increasingly driven by climate change,
extreme heat, and prolonged droughts. This project builds a complete machine learning pipeline that
predicts **how a wildfire is likely to spread** over the next few hours using:

- **NASA FIRMS** satellite fire detections (MODIS / VIIRS)
- **Meteorological data** — temperature, humidity, wind speed/direction, precipitation
- **Geographic features** — elevation, slope, aspect, land cover
- **Vegetation features** — NDVI, fuel moisture, vegetation density
- **Drought indices** — PDSI, KBDI (Keetch–Byram Drought Index)

---

## 🎯 Problem Statement

Emergency response teams often lack accurate real-time tools to predict wildfire spread direction
and intensity. This system provides:

| Output | Description |
|---|---|
| **Spread Probability** | 0–100% chance a neighboring area will ignite |
| **Risk Zone Map** | Geographic heatmap of high/medium/low risk zones |
| **Burned Area Estimate** | Expected burned area in hectares |
| **Spread Distance** | Predicted spread distance in km (6-hour window) |

---

## 🗂️ Project Structure

```
wildfire_predictor/
│
├── main.py                         # ← Run this first! Full ML pipeline
├── dashboard.py                    # ← Interactive Streamlit dashboard
├── requirements.txt
│
├── src/
│   ├── data_generator.py           # Synthetic NASA FIRMS-like data generator
│   ├── feature_engineering.py      # Wind vectors, FWI, VPD, interactions
│   ├── models.py                   # RF, XGBoost, LightGBM + ensemble
│   └── visualization.py            # All matplotlib/seaborn plots
│
└── outputs/
    ├── plots/                      # 8 generated figures (PNG)
    ├── models/                     # Saved model files (.pkl)
    └── data/                       # Processed CSVs + report
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python main.py
```
This will:
- Generate 9,000 synthetic fire detection records
- Engineer 40+ features
- Train and cross-validate 3 models + ensemble
- Generate 8 visualisation figures
- Save models and a text report

### 3. Launch the dashboard
```bash
streamlit run dashboard.py
```

---

## 📊 Machine Learning Approach

### Models Trained

| Model | Key Hyperparameters | Advantage |
|---|---|---|
| **Random Forest** | 300 trees, max_depth=18, balanced weights | Robust, interpretable |
| **XGBoost** | 400 estimators, lr=0.08, colsample=0.80 | High accuracy, handles imbalance |
| **LightGBM** | 400 estimators, lr=0.07, 64 leaves | Fast training, great on tabular data |
| **Stacked Ensemble** | AUC-weighted probability averaging | Best overall performance |

### Evaluation Metrics
- **AUC-ROC** — Primary metric (handles class imbalance well)
- **F1 Score** — Balances precision and recall
- **Precision / Recall** — Critical for emergency response (minimize false negatives)
- **5-Fold Stratified Cross-Validation** — Robust performance estimation

---

## ⚙️ Feature Engineering

The `WildfireFeatureEngineer` transformer creates 40+ engineered features:

| Feature Category | Examples |
|---|---|
| **Wind vectors** | `wind_u`, `wind_v`, `wind_vector_magnitude` |
| **Fire Weather Index** | `ffmc`, `dmc`, `isi`, `bui`, `fwi` (Canadian FWI system) |
| **Atmospheric** | `vpd` (Vapour Pressure Deficit), `haines_index` |
| **Terrain risk** | `south_facing_factor`, `terrain_risk`, `elevation_band` |
| **Fuel composite** | `fuel_load`, `drought_fuel_risk` |
| **Satellite** | `log_frp`, `frp_per_pixel`, `high_confidence` |
| **Temporal** | `is_afternoon`, `season_risk` |
| **Interactions** | `wind_x_humidity_inv`, `temp_x_drought`, `frp_x_wind` |
| **Polynomial** | `wind_speed_sq`, `frp_sq`, `vpd_sq` |

---

## 📡 Data Sources

| Source | Description | Access |
|---|---|---|
| **NASA FIRMS** | Active fire detections (MODIS/VIIRS) | https://firms.modaps.eosdis.nasa.gov/ |
| **NOAA NWS** | Weather station data | https://www.weather.gov/wrh/Climate |
| **USGS** | Digital Elevation Models | https://earthexplorer.usgs.gov/ |
| **MODIS MCD12Q1** | Land cover classification | https://lpdaac.usgs.gov/ |
| **USFS RAWS** | Remote Automated Weather Stations | https://raws.dri.edu/ |
| **NCEI PDSI** | Palmer Drought Severity Index | https://www.ncei.noaa.gov/ |

> **Note:** This project uses synthetic data that statistically mirrors real NASA FIRMS data.
> To use real data, replace the `generate_wildfire_dataset()` call in `main.py` with your
> NASA FIRMS CSV download and follow the column mapping comments in `data_generator.py`.

---

## 🗺️ Dashboard Features

The Streamlit dashboard (`dashboard.py`) provides:

1. **🔮 Live Prediction** — Adjust weather/terrain sliders and get real-time spread probability
2. **🗺️ Risk Map** — Geographic heatmap of predicted fire spread probability
3. **📊 Model Performance** — ROC curves, confusion matrices, feature importance
4. **📋 Data Explorer** — Filter and explore the raw wildfire dataset

---

## 📈 Generated Visualisations

| Figure | Description |
|---|---|
| `01_data_overview.png` | Geographic fire map + correlation matrix |
| `02_feature_distributions.png` | Feature histograms split by class |
| `03_cv_summary.png` | Cross-validation AUC / F1 / Accuracy with error bars |
| `04_model_performance.png` | ROC curves + PR curves + metric bar chart |
| `05_feature_importance.png` | Top 15 features per model |
| `06_confusion_matrices.png` | Side-by-side confusion matrices |
| `07_spread_probability_map.png` | Geographic fire spread probability heatmap |
| `08_summary_dashboard.png` | All key insights in one view |

---

## 🔮 Future Enhancements

- [ ] **ConvLSTM** — Spatial-temporal deep learning for fire sequence prediction
- [ ] **CNN on satellite imagery** — Direct pixel-level fire detection (MODIS bands)
- [ ] **Vision Transformers** — Advanced satellite image analysis
- [ ] **Google Earth Engine** integration — Real-time satellite data streaming
- [ ] **GIS Dashboard** — Folium/Leaflet interactive maps with fire perimeter overlay
- [ ] **SHAP Explanations** — Feature attribution for each prediction
- [ ] **Real-time API** — FastAPI endpoint for live fire risk queries
- [ ] **Time-series forecasting** — Multi-step spread prediction (6h, 12h, 24h)

---

## 🧰 Tech Stack

```
Python 3.10+
├── Data Processing   : Pandas, NumPy, GeoPandas
├── Machine Learning  : Scikit-Learn, XGBoost, LightGBM
├── Deep Learning     : TensorFlow / PyTorch (planned)
├── Visualisation     : Matplotlib, Seaborn, Plotly
├── Dashboard         : Streamlit
├── Geospatial        : Rasterio, Folium (planned)
└── Model Persistence : Joblib
```

---

## 📄 License

This project is for educational and research purposes.
Real-world wildfire prediction systems should be validated with domain experts
and certified meteorologists before operational use.

---

## 🙏 Acknowledgements

- **NASA FIRMS** — Fire Information for Resource Management System
- **Canadian Forest Service** — Fire Weather Index documentation
- **USGS** — Geographic and terrain data standards
- **scikit-learn, XGBoost, LightGBM** — Open-source ML libraries
