"""
Wildfire Spread Predictor — Interactive Streamlit Dashboard
============================================================
Run with:
    streamlit run dashboard.py

Features:
  • Live fire spread prediction from user-adjusted weather sliders
  • Interactive probability heatmap over a geographic region
  • Model comparison table
  • Feature importance viewer
  • Raw data explorer
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import joblib

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).parent))
from src.data_generator     import generate_wildfire_dataset, get_data_summary
from src.feature_engineering import WildfireFeatureEngineer

# ── Single source of truth for risk tiers — used by gauge, card, and bars ──
RISK_LOW_MAX    = 0.35
RISK_MED_MAX    = 0.65

def risk_tier(p: float) -> tuple:
    """Return (label, color) for a probability, consistent across the whole UI."""
    if p >= RISK_MED_MAX:
        return "HIGH RISK", "#FF4500"
    elif p >= RISK_LOW_MAX:
        return "MEDIUM RISK", "#FF8C00"
    else:
        return "LOW RISK", "#4CAF50"

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "outputs" / "models"
DATA_DIR   = BASE_DIR / "outputs" / "data"
PLOTS_DIR  = BASE_DIR / "outputs" / "plots"

PALETTE = {
    "fire":    "#FF4500",
    "no_fire": "#1E90FF",
    "accent":  "#F0A500",
    "bg":      "#0D1117",
}

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🔥 Wildfire Spread Predictor",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0D1117; }
    .metric-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .risk-high   { color: #FF4500; font-size: 2rem; font-weight: bold; }
    .risk-medium { color: #FF8C00; font-size: 2rem; font-weight: bold; }
    .risk-low    { color: #4CAF50; font-size: 2rem; font-weight: bold; }
    h1 { color: #F0A500 !important; }
    h2 { color: #C9D1D9; }
    h3 { color: #8B949E; }
</style>
""", unsafe_allow_html=True)


# ===========================================================================
# Data & Model Loading
# ===========================================================================
@st.cache_data
def load_data():
    raw_path = DATA_DIR / "wildfire_raw.csv"
    if raw_path.exists():
        df = pd.read_csv(raw_path, parse_dates=["date"])
    else:
        st.warning("Pre-computed data not found — generating fresh dataset …")
        df = generate_wildfire_dataset(n_samples=5000, seed=42)
    return df


@st.cache_resource
def load_models():
    """Load pre-trained models from disk."""
    model_map = {}
    for name, fname in [
        ("Random Forest", "random_forest.pkl"),
        ("XGBoost",       "xgboost.pkl"),
        ("LightGBM",      "lightgbm.pkl"),
    ]:
        path = MODELS_DIR / fname
        if path.exists():
            model_map[name] = joblib.load(path)
    return model_map


@st.cache_resource
def get_feature_engineer():
    return WildfireFeatureEngineer(add_interactions=True, add_polynomials=True)


@st.cache_data
def load_results_table():
    p = DATA_DIR / "model_results.csv"
    if p.exists():
        return pd.read_csv(p, index_col=0)
    return None


@st.cache_resource
def load_feature_names():
    """Load the exact feature names used during model training."""
    p = MODELS_DIR / "feature_names.pkl"
    if p.exists():
        return joblib.load(p)
    return None


def align_features(X: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Reorder and fill X to exactly match the training feature columns.
    Fixes: ValueError: feature names must be in the same order as during fit.
    """
    if feature_names is None:
        return X
    # Add any columns that are missing (fill with 0)
    for col in feature_names:
        if col not in X.columns:
            X[col] = 0.0
    # Return only training columns in the exact training order
    return X[feature_names]


# ---------------------------------------------------------------------------
# Single-point prediction helper
# ---------------------------------------------------------------------------
def build_single_sample(params: dict) -> pd.DataFrame:
    """Wrap user slider values into a single-row DataFrame for prediction."""
    row = {
        "latitude":           params["lat"],
        "longitude":          params["lon"],
        "frp":                params["frp"],
        "brightness_temp":    310 + params["frp"] * 0.022,
        "scan":               1.0,
        "track":              1.0,
        "confidence_pct":     80,
        "temperature":        params["temperature"],
        "humidity":           params["humidity"],
        "wind_speed":         params["wind_speed"],
        "wind_direction":     params["wind_direction"],
        "precipitation_24h":  params["precip"],
        "dew_point":          params["temperature"] - (100 - params["humidity"]) / 5.0,
        "elevation":          params["elevation"],
        "slope":              params["slope"],
        "aspect":             params["aspect"],
        "ndvi":               params["ndvi"],
        "vegetation_density": params["veg_density"],
        "fuel_moisture":      params["humidity"] * 0.38,
        "land_cover":         params["land_cover"],
        "drought_index":      params["drought"],
        "kbdi":               params["kbdi"],
        "prev_fire_count":    params["prev_fires"],
        "dist_to_road":       params["dist_road"],
        "dist_to_water":      params["dist_water"],
        "hour":               14,           # afternoon peak
        "day_of_year":        210,          # summer
    }
    return pd.DataFrame([row])


# ---------------------------------------------------------------------------
# Probability gauge plot
# ---------------------------------------------------------------------------
def gauge_plot(probability: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4, 2.8), facecolor="#0D1117")
    ax.set_facecolor("#0D1117")

    # Gauge arc
    theta = np.linspace(np.pi, 0, 200)
    # Background arc
    ax.plot(np.cos(theta), np.sin(theta), lw=18, color="#21262D", solid_capstyle="butt")

    # Coloured fill up to probability
    fill_theta = np.linspace(np.pi, np.pi - probability * np.pi, 200)
    _, color = risk_tier(probability)
    ax.plot(np.cos(fill_theta), np.sin(fill_theta), lw=18, color=color,
            solid_capstyle="butt")

    # Needle
    angle = np.pi - probability * np.pi
    ax.annotate("", xy=(0.72 * np.cos(angle), 0.72 * np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", color="white",
                                lw=2.5, mutation_scale=18))
    ax.plot(0, 0, "o", color="white", ms=8, zorder=5)

    ax.text(0, -0.35, f"{probability*100:.1f}%",
            ha="center", va="center", fontsize=22, fontweight="bold", color=color)

    label_text, _ = risk_tier(probability)
    icon = {"HIGH RISK": "🔥", "MEDIUM RISK": "⚠️", "LOW RISK": "✅"}[label_text]
    ax.text(0, -0.60, f"{label_text} {icon}", ha="center", va="center",
            fontsize=11, color=color)

    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-0.85, 1.05)
    ax.axis("off")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Geographic heatmap for multiple points
# ---------------------------------------------------------------------------
def map_plot(df: pd.DataFrame, model, fe: WildfireFeatureEngineer) -> plt.Figure:
    plt.rcParams.update({
        "figure.facecolor": "#0D1117",
        "axes.facecolor":   "#0D1117",
        "axes.edgecolor":   "#21262D",
        "text.color":       "#C9D1D9",
        "xtick.color":      "#C9D1D9",
        "ytick.color":      "#C9D1D9",
    })

    sample = df.sample(n=min(3000, len(df)), random_state=42)
    X_map  = fe.fit_transform(sample)
    # Load feature names for alignment
    fn_path = BASE_DIR / "outputs" / "models" / "feature_names.pkl"
    if fn_path.exists():
        import joblib as _jl
        _fn = _jl.load(fn_path)
        for col in _fn:
            if col not in X_map.columns:
                X_map[col] = 0.0
        X_map = X_map[_fn]
    proba  = model.predict_proba(X_map)[:, 1]

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0D1117")
    ax.set_facecolor("#0D1117")
    sc = ax.scatter(sample["longitude"], sample["latitude"],
                    c=proba, cmap="RdYlGn_r", s=14, alpha=0.75,
                    vmin=0, vmax=1)
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Spread Probability", color="#C9D1D9")
    cbar.ax.yaxis.set_tick_params(color="#C9D1D9")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#C9D1D9")

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("Predicted Fire Spread Probability — Geographic View",
                 color="#F0A500", fontsize=12)
    ax.grid(True, color="#21262D", linestyle="--", alpha=0.5)
    fig.tight_layout()
    return fig


# ===========================================================================
# DASHBOARD LAYOUT
# ===========================================================================
def main():
    # ── Header ──────────────────────────────────────────────────────────────
    st.markdown("""
    # 🔥 Wildfire Spread Predictor
    **AI-powered wildfire spread risk assessment using satellite & weather data**
    """)
    st.markdown("---")

    # ── Load resources ───────────────────────────────────────────────────────
    df            = load_data()
    models        = load_models()
    fe            = get_feature_engineer()
    results       = load_results_table()
    feature_names = load_feature_names()

    if not models:
        st.error("⚠️ No trained models found. Please run `python main.py` first.")
        st.stop()

    # ── Sidebar — Controls ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## 🛰️ Satellite & Weather Inputs")
        st.markdown("Adjust parameters to predict fire spread probability.")

        st.markdown("### 📡 Satellite Data (NASA FIRMS)")
        frp     = st.slider("Fire Radiative Power (MW)", 1, 4000, 350, 10)
        conf    = st.selectbox("Detection Confidence", [30, 55, 80, 95], index=2)

        st.markdown("### 🌡️ Weather Conditions")
        temp    = st.slider("Temperature (°C)", 10, 50, 35)
        hum     = st.slider("Humidity (%)", 5, 95, 20)
        wind    = st.slider("Wind Speed (km/h)", 0, 90, 30)
        wind_dir= st.slider("Wind Direction (°)", 0, 359, 180)
        precip  = st.slider("Precipitation 24h (mm)", 0.0, 50.0, 0.0, 0.5)

        st.markdown("### 🏔️ Terrain")
        elev    = st.slider("Elevation (m)", 0, 3000, 500)
        slope   = st.slider("Slope (°)", 0, 40, 12)
        aspect  = st.slider("Aspect (°)", 0, 360, 180)

        st.markdown("### 🌲 Vegetation & Drought")
        ndvi      = st.slider("NDVI (vegetation index)", 0.0, 1.0, 0.60, 0.01)
        veg_den   = st.slider("Vegetation Density", 0.0, 1.0, 0.65, 0.01)
        drought   = st.slider("Drought Index (PDSI)", -8.0, 6.0, -2.5, 0.1)
        kbdi      = st.slider("KBDI (0–800)", 0, 800, 350)

        st.markdown("### 📍 Location & Context")
        lat       = st.number_input("Latitude",  min_value=30.0, max_value=49.0, value=37.5)
        lon       = st.number_input("Longitude", min_value=-125.0, max_value=-110.0, value=-120.0)
        prev_f    = st.slider("Nearby active fires (count)", 0, 20, 3)
        dist_r    = st.slider("Distance to road (km)", 0.0, 60.0, 8.0, 0.5)
        dist_w    = st.slider("Distance to water (km)", 0.0, 120.0, 15.0, 1.0)
        lc_map    = {1:"Forest", 2:"Shrubland", 3:"Grassland", 5:"Mixed Forest",
                     9:"Cropland", 10:"Urban", 11:"Barren"}
        lc_choice = st.selectbox("Land Cover Type",
                                 options=list(lc_map.values()), index=0)
        lc_id     = [k for k, v in lc_map.items() if v == lc_choice][0]

        st.markdown("---")
        model_options = ["Ensemble (All 3 Models)"] + list(models.keys())
        model_choice  = st.selectbox("🤖 Prediction Model", model_options, index=0,
                                     help="Ensemble averages all 3 models for a more "
                                          "robust estimate. Pick a single model to see "
                                          "exactly what that model predicts.")
        st.caption("Predictions update live as you adjust the inputs above.")

    # ── Main Content ─────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔮 Live Prediction", "🗺️ Risk Map",
        "📊 Model Performance", "📋 Data Explorer"
    ])

    # ────────────────────────────────────────────────────────────────────────
    # TAB 1 — LIVE PREDICTION
    # ────────────────────────────────────────────────────────────────────────
    with tab1:
        st.markdown("## 🔮 Real-Time Fire Spread Prediction")

        params = dict(
            lat=lat, lon=lon, frp=frp, temperature=temp,
            humidity=hum, wind_speed=wind, wind_direction=wind_dir,
            precip=precip, elevation=elev, slope=slope, aspect=aspect,
            ndvi=ndvi, veg_density=veg_den, drought=drought, kbdi=kbdi,
            prev_fires=prev_f, dist_road=dist_r, dist_water=dist_w,
            land_cover=lc_id,
        )

        sample_df = build_single_sample(params)
        X_sample  = fe.fit_transform(sample_df)
        X_sample  = align_features(X_sample, feature_names)   # fix column order

        # Get every model's prediction once — used for ensemble + agreement check
        all_probas = {
            mname: float(mobj.predict_proba(X_sample)[:, 1][0])
            for mname, mobj in models.items()
        }
        ensemble_proba = float(np.mean(list(all_probas.values())))
        proba_spread   = max(all_probas.values()) - min(all_probas.values())
        is_ensemble    = (model_choice == "Ensemble (All 3 Models)")

        # The headline now genuinely reflects the sidebar choice:
        #   - "Ensemble" -> average of all 3 models (more stable, recommended)
        #   - a named model -> that model's own prediction, exactly as shown
        #     in its row of the breakdown below
        proba = ensemble_proba if is_ensemble else all_probas[model_choice]
        risk_label, risk_color = risk_tier(proba)
        subtitle = ("Average of all 3 models" if is_ensemble
                    else f"{model_choice} prediction")

        col1, col2, col3 = st.columns([1.2, 1.8, 1])

        with col1:
            st.markdown("### Risk Gauge")
            fig_gauge = gauge_plot(proba)
            st.pyplot(fig_gauge, use_container_width=True)

        with col2:
            st.markdown("### Input Summary")
            col2a, col2b = st.columns(2)
            metrics = [
                ("🌡️ Temperature", f"{temp}°C"),
                ("💧 Humidity",    f"{hum}%"),
                ("💨 Wind Speed",  f"{wind} km/h"),
                ("🔥 FRP",         f"{frp} MW"),
                ("⛰️ Elevation",   f"{elev} m"),
                ("🌿 Veg Density", f"{veg_den:.2f}"),
                ("🏜️ KBDI",        f"{kbdi}"),
                ("🌧️ Precip 24h",  f"{precip} mm"),
            ]
            for i, (label, val) in enumerate(metrics):
                if i % 2 == 0:
                    col2a.metric(label, val)
                else:
                    col2b.metric(label, val)

        with col3:
            st.markdown("### Prediction Output")
            risk_icon = {"HIGH RISK": "🔴", "MEDIUM RISK": "🟠", "LOW RISK": "🟢"}[risk_label]
            st.markdown(f"""
            <div class="metric-card">
                <div style="font-size:2.5rem">{risk_icon}</div>
                <div style="font-size:1.3rem; font-weight:bold; color:{risk_color}">
                    {risk_label}
                </div>
                <br/>
                <div style="color:#8B949E">Spread Probability</div>
                <div style="font-size:2rem; color:{risk_color}; font-weight:bold">
                    {proba*100:.1f}%
                </div>
                <br/>
                <div style="color:#8B949E; font-size:0.85rem">{subtitle}</div>
            </div>
            """, unsafe_allow_html=True)

            # ── Model agreement warning ──────────────────────────────────
            # Flags cases like RF=35%, XGB=32%, LGBM=63% — large disagreement
            # means the prediction sits near a decision boundary and should
            # be treated with extra caution rather than taken at face value.
            if proba_spread > 0.25:
                warn_text = (
                    f"⚠️ Models disagree by {proba_spread*100:.0f} pts — this input sits "
                    f"near a decision boundary. Treat as uncertain."
                    if is_ensemble else
                    f"⚠️ Other models disagree with {model_choice} by up to "
                    f"{proba_spread*100:.0f} pts. Switch to \"Ensemble\" above for a "
                    f"more robust estimate."
                )
                st.markdown(f"""
                <div style="background:#3D2B0B; border:1px solid #F0A500; border-radius:6px;
                     padding:8px 12px; margin-top:8px; font-size:0.8rem; color:#F0A500">
                    {warn_text}
                </div>
                """, unsafe_allow_html=True)

            # All model predictions
            st.markdown("#### Individual Model Predictions")
            for mname in models.keys():
                p = all_probas[mname]
                _, bar_color = risk_tier(p)
                star = " ⭐" if mname == model_choice else ""
                st.markdown(f"""
                <div style="margin-bottom:6px">
                    <span style="color:#8B949E; font-size:0.9rem">{mname}{star}</span>
                    <div style="background:#21262D; border-radius:4px; height:18px; margin-top:2px">
                        <div style="background:{bar_color}; width:{p*100:.0f}%; height:100%;
                             border-radius:4px; text-align:right; padding-right:4px;
                             font-size:0.75rem; line-height:18px; color:white">
                            {p*100:.1f}%
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            caption_text = (
                "⭐ = drives the gauge above  |  no model selected = showing the average of all three"
                if is_ensemble else
                "⭐ = currently selected — its score above is exactly what the gauge shows"
            )
            st.caption(caption_text)

        # Key risk factors
        # All four use the SAME 0.35 / 0.65 thresholds as the main risk gauge,
        # and the label is always computed from the SAME percentage that is
        # displayed (previously the drought check compared the raw index
        # against -3 while showing a totally different "66%" figure, so the
        # number and the label could contradict each other).
        def _level(p, low, mid, high):
            return high if p >= 0.65 else (mid if p >= 0.35 else low)

        st.markdown("---")
        st.markdown("### 🎯 Key Risk Drivers for This Prediction")
        col_r1, col_r2, col_r3, col_r4 = st.columns(4)

        weather_risk = (temp/50)*0.3 + (1-hum/100)*0.4 + (wind/90)*0.3
        col_r1.metric("Weather Risk", f"{weather_risk*100:.0f}%",
                      delta=_level(weather_risk, "Low", "Moderate", "High"),
                      delta_color="inverse")

        fuel_risk = veg_den * (1 - hum*0.38/45)
        col_r2.metric("Fuel Load Risk", f"{fuel_risk*100:.0f}%",
                      delta=_level(fuel_risk, "Low", "Moderate", "High"),
                      delta_color="inverse")

        frp_norm = np.log1p(frp) / np.log1p(4500)
        col_r3.metric("Fire Intensity", f"{frp_norm*100:.0f}%",
                      delta=_level(frp_norm, "Low", "Moderate", "Extreme"),
                      delta_color="inverse")

        drought_risk = (-drought + 8) / 16
        col_r4.metric("Drought Severity", f"{drought_risk*100:.0f}%",
                      delta=_level(drought_risk, "Normal", "Moderate", "Severe"),
                      delta_color="inverse")

    # ────────────────────────────────────────────────────────────────────────
    # TAB 2 — RISK MAP
    # ────────────────────────────────────────────────────────────────────────
    with tab2:
        st.markdown("## 🗺️ Geographic Fire Spread Risk Map")
        st.markdown("Predicted spread probability for sampled fire detections.")

        map_model_name = st.selectbox("Map model", list(models.keys()),
                                      index=2, key="map_model")
        map_model      = models[map_model_name]

        with st.spinner("Generating risk map …"):
            fig_map = map_plot(df, map_model, WildfireFeatureEngineer(True, True))
            st.pyplot(fig_map, use_container_width=True)

        # Risk zone summary
        st.markdown("### Risk Zone Summary")
        fe2    = WildfireFeatureEngineer(True, True)
        X_all  = fe2.fit_transform(df.sample(n=2000, random_state=1))
        probas = map_model.predict_proba(X_all)[:, 1]
        col_z1, col_z2, col_z3, col_z4 = st.columns(4)
        col_z1.metric("🔴 High Risk (≥75%)",    f"{(probas>=0.75).sum():,} pts")
        col_z2.metric("🟠 Medium Risk (50–75%)", f"{((probas>=0.5)&(probas<0.75)).sum():,} pts")
        col_z3.metric("🟡 Low Risk (25–50%)",    f"{((probas>=0.25)&(probas<0.5)).sum():,} pts")
        col_z4.metric("🟢 Minimal (<25%)",        f"{(probas<0.25).sum():,} pts")

    # ────────────────────────────────────────────────────────────────────────
    # TAB 3 — MODEL PERFORMANCE
    # ────────────────────────────────────────────────────────────────────────
    with tab3:
        st.markdown("## 📊 Model Performance Comparison")

        if results is not None:
            st.dataframe(results, use_container_width=True)
        else:
            st.info("Run `python main.py` to generate model comparison results.")

        # Show pre-computed plots
        perf_plot = PLOTS_DIR / "04_model_performance.png"
        fi_plot   = PLOTS_DIR / "05_feature_importance.png"
        cv_plot   = PLOTS_DIR / "03_cv_summary.png"
        cm_plot   = PLOTS_DIR / "06_confusion_matrices.png"

        if perf_plot.exists():
            st.markdown("### ROC & PR Curves + Metric Comparison")
            st.image(str(perf_plot), use_column_width=True)

        col_fi, col_cv = st.columns(2)
        if fi_plot.exists():
            with col_fi:
                st.markdown("### Feature Importance")
                st.image(str(fi_plot), use_column_width=True)
        if cv_plot.exists():
            with col_cv:
                st.markdown("### Cross-Validation Summary")
                st.image(str(cv_plot), use_column_width=True)

        if cm_plot.exists():
            st.markdown("### Confusion Matrices")
            st.image(str(cm_plot), use_column_width=True)

    # ────────────────────────────────────────────────────────────────────────
    # TAB 4 — DATA EXPLORER
    # ────────────────────────────────────────────────────────────────────────
    with tab4:
        st.markdown("## 📋 Dataset Explorer")

        col_f1, col_f2, col_f3 = st.columns(3)
        col_f1.metric("Total Records",    f"{len(df):,}")
        col_f2.metric("Fire Spread (1)",  f"{df['fire_spread'].sum():,}  ({df['fire_spread'].mean():.1%})")
        col_f3.metric("No Spread (0)",    f"{(df['fire_spread']==0).sum():,}  ({1-df['fire_spread'].mean():.1%})")

        st.markdown("### Filter & Explore")
        spread_filter = st.radio("Show records where fire_spread =",
                                 ["All", "1 (Spread)", "0 (No Spread)"],
                                 horizontal=True)
        show_df = df.copy()
        if spread_filter == "1 (Spread)":
            show_df = df[df["fire_spread"] == 1]
        elif spread_filter == "0 (No Spread)":
            show_df = df[df["fire_spread"] == 0]

        st.dataframe(show_df.head(500), use_container_width=True)

        st.markdown("### Statistical Summary")
        num_cols = ["frp", "temperature", "humidity", "wind_speed",
                    "elevation", "vegetation_density", "drought_index",
                    "burned_area_ha", "spread_distance_km"]
        st.dataframe(df[num_cols].describe().round(3), use_container_width=True)

        # Correlation matrix image
        overview = PLOTS_DIR / "01_data_overview.png"
        if overview.exists():
            st.markdown("### Dataset Overview")
            st.image(str(overview), use_column_width=True)


# ── Entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
