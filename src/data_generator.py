"""
Wildfire Dataset Generator
===========================
Generates a realistic synthetic wildfire dataset that mimics NASA FIRMS
(Fire Information for Resource Management System) satellite data combined
with weather station and geographic information system (GIS) features.

NASA FIRMS provides near real-time fire detections from:
  - MODIS (Terra & Aqua satellites) — 1 km resolution
  - VIIRS (S-NPP & NOAA-20) — 375 m resolution

Real data access: https://firms.modaps.eosdis.nasa.gov/
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple


# ---------------------------------------------------------------------------
# Land Cover Flammability Reference
# Based on MODIS Land Cover Type (MCD12Q1) classification
# ---------------------------------------------------------------------------
LAND_COVER_TYPES = {
    1: "Evergreen Needleleaf Forest",
    2: "Evergreen Broadleaf Forest",
    3: "Deciduous Needleleaf Forest",
    4: "Deciduous Broadleaf Forest",
    5: "Mixed Forest",
    6: "Closed Shrubland",
    7: "Open Shrubland",
    8: "Woody Savannas",
    9: "Savannas / Grassland",
    10: "Croplands",
    11: "Urban / Built-up",
    12: "Barren / Sparse Vegetation",
}

LAND_COVER_FLAMMABILITY = {
    1: 0.82,   # Evergreen Needleleaf — high resin content
    2: 0.70,   # Evergreen Broadleaf
    3: 0.78,   # Deciduous Needleleaf
    4: 0.68,   # Deciduous Broadleaf
    5: 0.75,   # Mixed Forest
    6: 0.80,   # Closed Shrubland — chaparral-like, highly flammable
    7: 0.72,   # Open Shrubland
    8: 0.65,   # Woody Savannas
    9: 0.60,   # Savannas / Grassland
    10: 0.40,  # Croplands
    11: 0.25,  # Urban
    12: 0.15,  # Barren
}

LAND_COVER_PROBABILITIES = [0.15, 0.10, 0.08, 0.08, 0.10,
                             0.12, 0.10, 0.08, 0.08, 0.05, 0.04, 0.02]


# ---------------------------------------------------------------------------
# Dataset Generator
# ---------------------------------------------------------------------------
def generate_wildfire_dataset(
    n_samples: int = 8000,
    seed: int = 42,
    class_balance: float = 0.40,   # Fraction that are positive (fire spread = 1)
) -> pd.DataFrame:
    """
    Generate a realistic synthetic wildfire detection dataset.

    The labels are derived from a physics-inspired spread risk score that
    weights FRP, weather, terrain, and vegetation features — matching the
    real-world behaviour documented in wildfire science literature.

    Parameters
    ----------
    n_samples : int
        Total number of fire detection records to generate.
    seed : int
        Random seed for reproducibility.
    class_balance : float
        Approximate fraction of samples with fire_spread == 1.

    Returns
    -------
    pd.DataFrame
        Full dataset with features and three target columns:
          fire_spread        — binary (0 / 1)
          burned_area_ha     — estimated hectares burned (regression)
          spread_distance_km — spread distance in 6 h (regression)
    """
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Geographic / Location Features
    # ------------------------------------------------------------------
    # Simulating a California-like fire-prone region
    lat = rng.uniform(33.0, 42.0, n_samples)
    lon = rng.uniform(-124.0, -115.0, n_samples)
    elevation = np.abs(rng.normal(650, 450, n_samples))     # metres
    elevation = np.clip(elevation, 0, 3500)
    slope     = rng.uniform(0, 40, n_samples)               # degrees
    aspect    = rng.uniform(0, 360, n_samples)              # compass degrees

    # ------------------------------------------------------------------
    # 2. NASA FIRMS Satellite Features (MODIS/VIIRS)
    # ------------------------------------------------------------------
    # Fire Radiative Power (MW) — log-normal, typical range 1–4000 MW
    frp = rng.lognormal(mean=3.0, sigma=1.6, size=n_samples)
    frp = np.clip(frp, 0.5, 4500)

    # Brightness temperature at 4-μm channel (Kelvin)
    brightness_temp = 310 + frp * 0.022 + rng.normal(0, 7, n_samples)
    brightness_temp = np.clip(brightness_temp, 295, 510)

    # Satellite scan / track pixel dimensions (km) — MODIS-specific
    scan  = rng.uniform(0.5, 5.0, n_samples)
    track = rng.uniform(0.5, 5.0, n_samples)

    # Detection confidence: 0=low, 1=nominal, 2=high (VIIRS) or 0/50/100 (MODIS)
    confidence_pct = rng.choice([30, 55, 80, 95], n_samples, p=[0.12, 0.23, 0.38, 0.27])

    # ------------------------------------------------------------------
    # 3. Meteorological Features
    # ------------------------------------------------------------------
    temperature = rng.normal(31, 9, n_samples)              # °C
    temperature = np.clip(temperature, 8, 50)

    # Humidity anti-correlated with temperature (realistic)
    humidity = 95 - temperature * 1.6 + rng.normal(0, 10, n_samples)
    humidity = np.clip(humidity, 4, 92)

    wind_speed     = rng.exponential(13, n_samples)         # km/h
    wind_speed     = np.clip(wind_speed, 0, 95)
    wind_direction = rng.uniform(0, 360, n_samples)         # degrees from N

    # Precipitation in past 24 h (mm) — right-skewed
    precipitation_24h = rng.exponential(0.8, n_samples)
    precipitation_24h = np.clip(precipitation_24h, 0, 60)

    # Dew point (°C) — derived from humidity & temperature (Magnus approximation)
    dew_point = temperature - ((100 - humidity) / 5.0)
    dew_point = np.clip(dew_point, -30, temperature)

    # ------------------------------------------------------------------
    # 4. Vegetation & Fuel Features
    # ------------------------------------------------------------------
    # NDVI: Normalized Difference Vegetation Index (−1 to 1)
    ndvi = rng.beta(3, 2, n_samples) * 0.85 + 0.05
    ndvi = np.clip(ndvi, -0.1, 1.0)

    # Fuel moisture content (%) — drier fuel burns / spreads faster
    fuel_moisture = humidity * 0.38 + rng.normal(0, 5, n_samples)
    fuel_moisture = np.clip(fuel_moisture, 2, 45)

    # Land cover type
    land_cover_ids = list(LAND_COVER_FLAMMABILITY.keys())
    land_cover = rng.choice(land_cover_ids, n_samples, p=LAND_COVER_PROBABILITIES)

    # Vegetation density (0–1) — higher in forested land cover types
    is_veg_dense = np.isin(land_cover, [1, 2, 3, 4, 5, 6, 8])
    veg_density  = np.where(
        is_veg_dense,
        rng.beta(4, 2, n_samples),
        rng.beta(1.5, 5, n_samples)
    )

    # ------------------------------------------------------------------
    # 5. Drought & Climate Features
    # ------------------------------------------------------------------
    # Palmer Drought Severity Index: −8 (extreme drought) to +8 (extreme wet)
    drought_index = rng.normal(-1.8, 2.8, n_samples)
    drought_index = np.clip(drought_index, -8, 6)

    # Keetch–Byram Drought Index (KBDI) 0–800, higher = greater drought
    kbdi = rng.beta(2, 3, n_samples) * 800
    kbdi += np.where(drought_index < -2, 100, 0)
    kbdi = np.clip(kbdi, 0, 800)

    # ------------------------------------------------------------------
    # 6. Contextual / Spatial Features
    # ------------------------------------------------------------------
    # Active fires within 10 km radius in past 6 hours
    prev_fire_count = rng.poisson(3.5, n_samples)

    # Distance to nearest road (km) — affects suppression access
    dist_to_road  = rng.exponential(6, n_samples)
    dist_to_road  = np.clip(dist_to_road, 0, 60)

    # Distance to nearest water body (km)
    dist_to_water = rng.exponential(12, n_samples)
    dist_to_water = np.clip(dist_to_water, 0, 120)

    # ------------------------------------------------------------------
    # 7. Temporal Features
    # ------------------------------------------------------------------
    base_date  = datetime(2022, 6, 1)
    days_off   = rng.integers(0, 180, n_samples)
    hour_of_day = rng.integers(0, 24, n_samples)
    dates      = [base_date + timedelta(days=int(d)) for d in days_off]
    day_of_year = np.array([(base_date + timedelta(days=int(d))).timetuple().tm_yday
                             for d in days_off])

    # ------------------------------------------------------------------
    # 8. Fire Spread Risk Score (Physics-Inspired Label Generation)
    # ------------------------------------------------------------------
    # Normalised components [0, 1]
    frp_norm       = np.log1p(frp) / np.log1p(4500)
    temp_norm      = (temperature - 8) / 42.0
    humid_inv      = 1.0 - humidity / 100.0
    wind_norm      = wind_speed / 95.0
    drought_norm   = (-drought_index + 8) / 16.0
    kbdi_norm      = kbdi / 800.0
    slope_norm     = slope / 40.0
    fuel_inv       = 1.0 - fuel_moisture / 45.0
    prev_norm      = np.log1p(prev_fire_count) / np.log1p(20)

    # Land-cover flammability weight
    land_flam = np.array([LAND_COVER_FLAMMABILITY[lc] for lc in land_cover])

    # Weighted risk score
    spread_score = (
        0.22 * frp_norm       +   # Satellite fire intensity
        0.18 * humid_inv      +   # Low humidity ↑ risk
        0.14 * wind_norm      +   # Strong wind ↑ spread
        0.12 * temp_norm      +   # High temperature ↑ risk
        0.10 * land_flam * veg_density +  # Fuel load
        0.08 * drought_norm   +   # Drought conditions
        0.06 * kbdi_norm      +   # Keetch-Byram index
        0.05 * slope_norm     +   # Terrain slope
        0.05 * fuel_inv       +   # Low fuel moisture
        0.00 * prev_norm          # Nearby fire context (used for features only)
    )

    # Add spatial cluster effect: nearby fires amplify spread
    cluster_boost = prev_norm * 0.05
    spread_score  = np.clip(spread_score + cluster_boost, 0, 1)

    # Add realistic noise
    spread_score += rng.normal(0, 0.04, n_samples)
    spread_score  = np.clip(spread_score, 0, 1)

    # Sigmoid threshold → binary label
    raw_prob     = 1 / (1 + np.exp(-9 * (spread_score - 0.50)))
    # Calibrate to hit target class_balance
    threshold    = np.quantile(raw_prob, 1 - class_balance)
    fire_spread  = (raw_prob >= threshold).astype(int)

    # ------------------------------------------------------------------
    # 9. Regression Targets
    # ------------------------------------------------------------------
    # Burned area (hectares) — log-normal given spread
    base_area    = rng.lognormal(mean=4.0, sigma=1.4, size=n_samples)
    burned_area  = np.where(
        fire_spread == 1,
        base_area * (1 + frp_norm * 2) * (1 + wind_norm) * humid_inv,
        0.0
    )
    burned_area  = np.clip(burned_area, 0, 80_000)

    # Spread distance in km (6-hour window)
    spread_dist  = np.where(
        fire_spread == 1,
        (wind_speed * 0.12 + frp_norm * 8) * humid_inv + rng.exponential(1.5, n_samples),
        0.0
    )
    spread_dist  = np.clip(spread_dist, 0, 60)

    # ------------------------------------------------------------------
    # 10. Assemble DataFrame
    # ------------------------------------------------------------------
    df = pd.DataFrame({
        # --- Temporal ---
        "date":               dates,
        "hour":               hour_of_day,
        "day_of_year":        day_of_year,

        # --- Location ---
        "latitude":           lat,
        "longitude":          lon,

        # --- NASA FIRMS Satellite ---
        "frp":                frp,
        "brightness_temp":    brightness_temp,
        "scan":               scan,
        "track":              track,
        "confidence_pct":     confidence_pct,

        # --- Meteorology ---
        "temperature":        temperature,
        "humidity":           humidity,
        "wind_speed":         wind_speed,
        "wind_direction":     wind_direction,
        "precipitation_24h":  precipitation_24h,
        "dew_point":          dew_point,

        # --- Terrain ---
        "elevation":          elevation,
        "slope":              slope,
        "aspect":             aspect,

        # --- Vegetation ---
        "ndvi":               ndvi,
        "vegetation_density": veg_density,
        "fuel_moisture":      fuel_moisture,
        "land_cover":         land_cover,

        # --- Drought / Climate ---
        "drought_index":      drought_index,
        "kbdi":               kbdi,

        # --- Spatial Context ---
        "prev_fire_count":    prev_fire_count,
        "dist_to_road":       dist_to_road,
        "dist_to_water":      dist_to_water,

        # --- Internal: Risk Score (for analysis) ---
        "spread_score":       spread_score,

        # --- Targets ---
        "fire_spread":        fire_spread,
        "burned_area_ha":     burned_area,
        "spread_distance_km": spread_dist,
    })

    return df


def load_or_generate(path: str = None, **kwargs) -> pd.DataFrame:
    """Load CSV from disk if available, otherwise generate and save it."""
    if path:
        try:
            df = pd.read_csv(path, parse_dates=["date"])
            print(f"[Data] Loaded {len(df):,} records from {path}")
            return df
        except FileNotFoundError:
            pass

    print("[Data] Generating synthetic wildfire dataset …")
    df = generate_wildfire_dataset(**kwargs)
    if path:
        df.to_csv(path, index=False)
        print(f"[Data] Saved {len(df):,} records to {path}")
    return df


def get_data_summary(df: pd.DataFrame) -> dict:
    """Return a summary dictionary for the dataset."""
    return {
        "total_records":      len(df),
        "fire_spread_count":  int(df["fire_spread"].sum()),
        "no_spread_count":    int((df["fire_spread"] == 0).sum()),
        "class_balance":      f"{df['fire_spread'].mean():.1%} positive",
        "avg_frp":            f"{df['frp'].mean():.1f} MW",
        "avg_temperature":    f"{df['temperature'].mean():.1f} °C",
        "avg_wind_speed":     f"{df['wind_speed'].mean():.1f} km/h",
        "avg_humidity":       f"{df['humidity'].mean():.1f} %",
        "avg_burned_area":    f"{df.loc[df['fire_spread']==1, 'burned_area_ha'].mean():.0f} ha",
        "date_range":         f"{df['date'].min().date()} → {df['date'].max().date()}",
    }
