"""
Feature Engineering Pipeline
==============================
Transforms raw wildfire detection features into model-ready engineered features.

Derived features include:
  • Wind vector components (u, v) and fire-alignment score
  • Canadian Fire Weather Index (FWI) proxy components
  • Spatial fire density and proximity features
  • Terrain-adjusted risk factors
  • Interaction and polynomial features
"""

import numpy as np
import pandas as pd
from typing import Tuple
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Helper maths
# ---------------------------------------------------------------------------
def _deg_to_rad(degrees: np.ndarray) -> np.ndarray:
    return degrees * np.pi / 180.0


def _wind_components(speed: np.ndarray, direction: np.ndarray):
    """Decompose wind into u (east–west) and v (north–south) components."""
    rad = _deg_to_rad(direction)
    u = -speed * np.sin(rad)   # negative → eastward
    v = -speed * np.cos(rad)   # negative → northward
    return u, v


def _south_facing_factor(aspect: np.ndarray) -> np.ndarray:
    """
    South-facing slopes (aspect ≈ 180°) dry out faster, increasing fire risk.
    Returns a [0, 1] factor where 1 = south-facing.
    """
    rad = _deg_to_rad(aspect)
    return (np.cos(rad - np.pi) + 1) / 2.0


def _fire_weather_index(temp: np.ndarray, humidity: np.ndarray,
                        wind: np.ndarray, precip: np.ndarray) -> np.ndarray:
    """
    Simplified Canadian Fire Weather Index (FWI) proxy.
    Higher = more severe fire weather.
    Real FWI: https://cwfis.cfs.nrcan.gc.ca/background/summary/fwi
    """
    # Fine Fuel Moisture Code (FFMC) proxy — 0–101, higher = drier fine fuels
    ffmc = 101 - humidity * 0.7 + temp * 0.3 - precip * 2
    ffmc = np.clip(ffmc, 0, 101)

    # Duff Moisture Code (DMC) proxy
    dmc = temp * 1.5 - humidity * 0.5 + 5
    dmc = np.clip(dmc, 0, 300)

    # Initial Spread Index (ISI) — combines FFMC and wind
    isi = 0.208 * wind * (np.exp(0.05039 * ffmc))
    isi = np.clip(isi, 0, 200)

    # Buildup Index (BUI)
    bui = (0.8 * dmc) / (dmc + 0.4) * 100
    bui = np.clip(bui, 0, 500)

    # FWI
    b   = 0.1 * isi * (0.626 * bui ** 0.809 + 2)
    fwi = np.exp(2.72 * (0.434 * np.log(b)) ** 0.647)
    fwi = np.clip(fwi, 0, 100)

    return ffmc, dmc, isi, bui, fwi


def _haines_index(temp: np.ndarray, dew_point: np.ndarray,
                  elevation: np.ndarray) -> np.ndarray:
    """
    Simplified Haines Index — atmosphere's potential contribution to wildfire
    growth. Range 2–6; 6 = extreme potential.
    """
    # Stability term (temperature lapse rate proxy)
    temp_diff = temp - dew_point
    stability = np.where(temp_diff < 3, 1, np.where(temp_diff < 8, 2, 3))

    # Moisture term (dew-point depression proxy)
    moisture = np.where(temp_diff < 5, 1, np.where(temp_diff < 10, 2, 3))

    haines = (stability + moisture).astype(float)

    # Adjust for elevation band (low/mid/high variant)
    haines += np.where(elevation > 2000, 0.5, np.where(elevation > 600, 0, -0.5))
    return np.clip(haines, 2, 6)


# ---------------------------------------------------------------------------
# Main Feature Engineering Class
# ---------------------------------------------------------------------------
class WildfireFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    sklearn-compatible transformer that engineers wildfire prediction features.

    Usage
    -----
    fe = WildfireFeatureEngineer()
    X_engineered = fe.fit_transform(df)
    """

    def __init__(self, add_interactions: bool = True, add_polynomials: bool = True):
        self.add_interactions = add_interactions
        self.add_polynomials  = add_polynomials
        self.feature_names_   = None

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y=None):
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # 1. Wind vector components
        u, v = _wind_components(df["wind_speed"].values, df["wind_direction"].values)
        df["wind_u"]  = u
        df["wind_v"]  = v
        df["wind_vector_magnitude"] = np.sqrt(u**2 + v**2)

        # 2. Terrain features
        df["south_facing_factor"] = _south_facing_factor(df["aspect"].values)
        df["terrain_risk"] = df["slope"] * df["south_facing_factor"]   # uphill spread + south exposure

        # Elevation bands (categorical-like ordinal)
        df["elevation_band"] = pd.cut(
            df["elevation"], bins=[-1, 300, 800, 1500, 2000, 3500],
            labels=[1, 2, 3, 4, 5]
        ).astype(float)

        # 3. Fire Weather Index components
        ffmc, dmc, isi, bui, fwi = _fire_weather_index(
            df["temperature"].values,
            df["humidity"].values,
            df["wind_speed"].values,
            df["precipitation_24h"].values,
        )
        df["ffmc"] = ffmc
        df["dmc"]  = dmc
        df["isi"]  = isi
        df["bui"]  = bui
        df["fwi"]  = fwi

        # 4. Haines Index
        dew_pt = df["dew_point"].values if "dew_point" in df.columns else (
            df["temperature"].values - (100 - df["humidity"].values) / 5.0
        )
        df["haines_index"] = _haines_index(
            df["temperature"].values, dew_pt, df["elevation"].values
        )

        # 5. Vapour Pressure Deficit (VPD) — kPa; high VPD → high fire risk
        # Using August-Roche-Magnus approximation
        T  = df["temperature"].values
        RH = df["humidity"].values
        es = 0.6108 * np.exp((17.27 * T) / (T + 237.3))   # saturation vapour pressure
        ea = es * RH / 100                                   # actual vapour pressure
        df["vpd"] = es - ea

        # 6. Composite weather risk index
        df["weather_risk_index"] = (
            (df["temperature"] / 50) * 0.25 +
            (1 - df["humidity"] / 100) * 0.30 +
            (df["wind_speed"] / 95) * 0.25 +
            df["fwi"] / 100 * 0.20
        )

        # 7. Satellite intensity features
        df["log_frp"]        = np.log1p(df["frp"])
        df["frp_per_pixel"]  = df["frp"] / (df["scan"] * df["track"] + 1e-6)
        df["high_confidence"]= (df["confidence_pct"] >= 80).astype(int)

        # 8. Fuel load composite
        df["fuel_load"] = df["vegetation_density"] * (1 - df["fuel_moisture"] / 45)
        df["fuel_load"] = np.clip(df["fuel_load"], 0, 1)

        # 9. Drought × Vegetation interaction
        df["drought_fuel_risk"] = (
            df["kbdi"] / 800 * df["fuel_load"]
        )

        # 10. Temporal features
        df["is_afternoon"] = ((df["hour"] >= 12) & (df["hour"] <= 18)).astype(int)
        df["season_risk"]  = np.where(
            df["day_of_year"].between(150, 300), 1.0,   # peak fire season
            np.where(df["day_of_year"].between(120, 330), 0.5, 0.1)
        )

        # 11. Interaction features (optional)
        if self.add_interactions:
            df["wind_x_humidity_inv"] = df["wind_speed"] * (1 - df["humidity"] / 100)
            df["temp_x_drought"]      = df["temperature"] * (-df["drought_index"] + 8) / 16
            df["frp_x_wind"]          = df["log_frp"] * df["wind_speed"]
            df["slope_x_wind"]        = df["slope"] * df["wind_speed"]
            df["fuel_x_wind"]         = df["fuel_load"] * df["wind_speed"]

        # 12. Polynomial features for key drivers (optional)
        if self.add_polynomials:
            df["wind_speed_sq"]  = df["wind_speed"] ** 2
            df["frp_sq"]         = df["log_frp"] ** 2
            df["vpd_sq"]         = df["vpd"] ** 2

        # ------------------------------------------------------------------
        # Drop raw columns that are leaked, ID-like, or replaced
        drop_cols = ["date", "spread_score", "burned_area_ha",
                     "spread_distance_km", "fire_spread"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns])

        # ------------------------------------------------------------------
        # Safety net: drop any remaining non-numeric columns.
        # Sklearn models cannot handle strings — this catches stray FIRMS
        # columns (e.g. daynight, confidence_raw) that may slip through.
        obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if obj_cols:
            print(f"  [FE] Dropping non-numeric columns: {obj_cols}")
            df = df.drop(columns=obj_cols)

        # Encode any categorical integer columns (e.g. land_cover, elevation_band)
        # as float so numpy/sklearn handle them uniformly
        df = df.astype({c: "float64"
                        for c in df.select_dtypes(include=["int64","int32","int8","uint8"]).columns})

        self.feature_names_ = list(df.columns)
        return df

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_ or []


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------
def build_feature_matrix(
    df: pd.DataFrame,
    target_col: str = "fire_spread",
    add_interactions: bool = True,
    add_polynomials: bool = True,
) -> Tuple:
    """
    Apply the full feature engineering pipeline and return X, y.

    Parameters
    ----------
    df           : Raw wildfire DataFrame from data_generator
    target_col   : Which column to use as label ('fire_spread', 'burned_area_ha',
                   or 'spread_distance_km')
    add_interactions : Whether to add interaction features
    add_polynomials  : Whether to add polynomial features

    Returns
    -------
    X : pd.DataFrame  — engineered feature matrix
    y : pd.Series     — target vector
    feature_names : list[str]
    """
    from typing import Tuple

    y = df[target_col].copy()

    fe = WildfireFeatureEngineer(
        add_interactions=add_interactions,
        add_polynomials=add_polynomials,
    )
    X = fe.fit_transform(df)

    print(f"[Features] {X.shape[1]} features × {X.shape[0]:,} samples")
    print(f"[Target]   '{target_col}' | "
          f"class balance: {y.mean():.1%}" if target_col == "fire_spread"
          else f"[Target] '{target_col}' | mean: {y.mean():.2f}")

    return X, y, fe.feature_names_
