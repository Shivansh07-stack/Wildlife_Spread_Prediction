"""
Wildfire Spread Predictor — Main Pipeline (Real NASA FIRMS Data)
=================================================================
Updated pipeline that fetches LIVE fire detections from NASA FIRMS API
and real weather data from Open-Meteo (free, no key required).

Modes:
  --mode firms   : Fetch real FIRMS data + train + predict  (default)
  --mode synthetic: Use synthetic data only (original behaviour)

Run:
  python main.py --map_key YOUR_FIRMS_MAP_KEY
  python main.py --map_key YOUR_KEY --bbox "68,8,97,37" --days 7
  python main.py --mode synthetic          # no key needed

Get your FIRMS MAP_KEY → https://firms.modaps.eosdis.nasa.gov/api/map_key/
"""

import sys
import time
import warnings
import argparse
from pathlib import Path

# ── Force UTF-8 console output (fixes UnicodeEncodeError on Windows cmd.exe) ──
# Windows cmd.exe defaults to a legacy codepage (cp1252 / cp437) that cannot
# encode characters like checkmarks, arrows, or the degree sign used below.
# Without this, the script can crash mid-run with:
#   UnicodeEncodeError: 'charmap' codec can't encode character ...
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

import numpy as np
import pandas as pd
import requests
import joblib

# ── Project imports ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from src.data_generator      import generate_wildfire_dataset, get_data_summary
from src.feature_engineering import WildfireFeatureEngineer, build_feature_matrix
from src.models              import build_and_evaluate_models, build_results_table
from src.visualization       import (
    plot_data_overview,
    plot_model_performance,
    plot_feature_importance,
    plot_confusion_matrices,
    plot_spread_probability_map,
    plot_cv_summary,
    plot_feature_distributions,
    plot_summary_dashboard,
)

warnings.filterwarnings("ignore")

# ── Output directories ─────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
PLOTS_DIR  = BASE_DIR / "outputs" / "plots"
MODELS_DIR = BASE_DIR / "outputs" / "models"
DATA_DIR   = BASE_DIR / "outputs" / "data"
for d in [PLOTS_DIR, MODELS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── FIRMS confidence string → numeric ─────────────────────────────────────
CONFIDENCE_MAP = {
    "low": 30, "l": 30,
    "nominal": 65, "n": 65,
    "high": 90, "h": 90,
}


# ===========================================================================
# NASA FIRMS API day limits per satellite source
SOURCE_DAY_LIMITS = {
    "VIIRS_NOAA20_NRT": 5,   # NOAA-20 VIIRS: max 5 days
    "VIIRS_NOAA21_NRT": 5,   # NOAA-21 VIIRS: max 5 days
    "VIIRS_SNPP_NRT":   5,   # Suomi-NPP VIIRS: max 5 days
    "MODIS_NRT":        10,  # MODIS Terra/Aqua: max 10 days
}


# ===========================================================================
# STEP 1A — FETCH REAL NASA FIRMS DATA
# ===========================================================================
def fetch_firms_data(
    map_key: str,
    bbox: str    = "68,8,97,37",
    days: int    = 5,
    source: str  = "VIIRS_NOAA20_NRT",
) -> "pd.DataFrame | None":
    """
    Fetch near real-time fire detections from the NASA FIRMS CSV API.

    Supported sources & day limits
    --------------------------------
    VIIRS_NOAA20_NRT  -- NOAA-20 VIIRS, 375 m, max 5 days  (recommended)
    VIIRS_SNPP_NRT    -- Suomi-NPP VIIRS, 375 m, max 5 days
    MODIS_NRT         -- Terra/Aqua MODIS, 1 km, max 10 days

    API docs: https://firms.modaps.eosdis.nasa.gov/api/
    """
    # Clamp days to the source-specific maximum BEFORE building the URL
    max_days = SOURCE_DAY_LIMITS.get(source, 5)
    if days > max_days:
        print(f"  Warning: {source} supports max {max_days} days ")
        print(f"  Clamping --days from {days} to {max_days}")
        days = max_days

    sep = "=" * 65
    print(f"\n{sep}")
    print("  STEP 1A -- FETCH NASA FIRMS FIRE DETECTIONS")
    print(sep)
    print(f"  Source  : {source}")
    print(f"  Region  : {bbox}  (west,south,east,north)")
    print(f"  Days    : last {days} days  (API max for this source: {max_days})")

    url = (f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
           f"{map_key}/{source}/{bbox}/{days}")


    try:
        print(f"\n  Connecting to FIRMS API …")
        resp = requests.get(url, timeout=30)

        # ── Error handling ─────────────────────────────────────────
        if resp.status_code == 401:
            print("  ✗ ERROR 401 — Invalid MAP_KEY. "
                  "Get yours at firms.modaps.eosdis.nasa.gov/api/map_key/")
            return None
        if resp.status_code == 429:
            print("  ✗ ERROR 429 — Rate limit hit. Wait 10 min and retry.")
            return None
        if resp.status_code != 200:
            print(f"  ✗ ERROR {resp.status_code}: {resp.text[:200]}")
            return None

        # ── Parse CSV ─────────────────────────────────────────────
        from io import StringIO
        df = pd.read_csv(StringIO(resp.text))

        if df.empty or len(df) == 0:
            print("  ⚠ No fire detections found for this region/period.")
            print("  Tip: try increasing --days or widening the --bbox.")
            return None

        print(f"  ✓ Downloaded {len(df):,} fire detections")
        print(f"  Columns: {list(df.columns)}")

    except requests.exceptions.ConnectionError:
        print("  ✗ Connection failed — check internet access.")
        return None
    except Exception as e:
        print(f"  ✗ Unexpected error: {e}")
        return None

    # ── Normalise column names ─────────────────────────────────────────────
    # VIIRS columns:  latitude, longitude, bright_ti4, bright_ti5, frp,
    #                 confidence, acq_date, acq_time, satellite, instrument,
    #                 scan, track, version, type, daynight
    # MODIS columns:  latitude, longitude, brightness, bright_t31, frp,
    #                 confidence, acq_date, acq_time, satellite, instrument,
    #                 scan, track, version
    col = df.columns.tolist()

    # Brightness temperature (4-μm channel)
    if "bright_ti4" in col:
        df = df.rename(columns={"bright_ti4": "brightness_temp"})
    elif "brightness" in col:
        df = df.rename(columns={"brightness": "brightness_temp"})

    # Keep secondary brightness if present
    if "bright_ti5" in col:
        df = df.rename(columns={"bright_ti5": "brightness_temp2"})
    elif "bright_t31" in col:
        df = df.rename(columns={"bright_t31": "brightness_temp2"})

    # ── Date / Time ────────────────────────────────────────────────────────
    df["date"]        = pd.to_datetime(df["acq_date"], errors="coerce")
    df["day_of_year"] = df["date"].dt.dayofyear.fillna(180).astype(int)

    # acq_time is HHMM integer — extract hour
    if "acq_time" in df.columns:
        df["hour"] = (df["acq_time"].astype(str)
                        .str.zfill(4).str[:2]
                        .astype(int))
    else:
        df["hour"] = 13   # default afternoon peak

    # ── Confidence → numeric ───────────────────────────────────────────────
    def _parse_conf(v):
        if isinstance(v, str):
            return CONFIDENCE_MAP.get(v.strip().lower(), 65)
        try:
            return float(v)
        except Exception:
            return 65

    df["confidence_pct"] = df["confidence"].apply(_parse_conf)

    # ── FRP cleanup ────────────────────────────────────────────────────────
    df["frp"] = (pd.to_numeric(df["frp"], errors="coerce")
                   .fillna(10.0).clip(0.1, 5000))

    # ── Scan / Track ───────────────────────────────────────────────────────
    if "scan" not in df.columns:
        df["scan"]  = 0.375   # VIIRS nominal pixel size
    if "track" not in df.columns:
        df["track"] = 0.375

    # ── Spatial context: count nearby simultaneous fire pixels ────────────
    print("  Computing spatial fire density …")
    df = _add_prev_fire_count(df, radius_deg=0.10)

    # ── Drop raw helper columns ────────────────────────────────────────────
    # Drop all raw FIRMS string / ID columns that cannot go into the model
    drop_raw = [
        "acq_date", "acq_time",
        "confidence", "confidence_raw",   # replaced by confidence_pct (numeric)
        "daynight",                          # 'D' / 'N' string
        "satellite", "instrument",
        "version", "type",
    ]
    df = df.drop(columns=[c for c in drop_raw if c in df.columns])

    # Safety net: drop any remaining object-dtype columns (catches future FIRMS changes)
    str_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    non_date = [c for c in str_cols if c != "date"]
    if non_date:
        print(f"  ⚠ Dropping unexpected string columns: {non_date}")
        df = df.drop(columns=non_date)

    print(f"  ✓ FIRMS data ready — {len(df):,} records, "
          f"{df['date'].min().date()} → {df['date'].max().date()}")
    return df.reset_index(drop=True)


def _add_prev_fire_count(df: pd.DataFrame,
                          radius_deg: float = 0.10) -> pd.DataFrame:
    """Count co-located fire pixels within radius_deg (~11 km)."""
    lats  = df["latitude"].values
    lons  = df["longitude"].values
    cnts  = []
    for lat, lon in zip(lats, lons):
        mask = ((np.abs(lats - lat) <= radius_deg) &
                (np.abs(lons - lon) <= radius_deg))
        cnts.append(int(mask.sum()) - 1)      # subtract self
    df["prev_fire_count"] = np.clip(cnts, 0, 20)
    return df


# ===========================================================================
# STEP 1B — FETCH WEATHER DATA (Open-Meteo — Free, No API Key)
# ===========================================================================
def fetch_open_meteo_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fetch daily-average weather using Open-Meteo BATCH API.

    Key optimisations:
      1. Grid coarsened 0.5 deg -> 1.0 deg  (fewer unique cells)
      2. Up to 50 locations per HTTP request (batch mode)
      3. Progress printed per batch so terminal is not silent
      4. No per-request sleep needed

    Open-Meteo batch docs: https://open-meteo.com/en/docs
    No API key required.
    """
    BATCH_SIZE = 50
    GRID_DEG   = 1.0

    sep = "=" * 65
    print(f"\n{sep}")
    print("  STEP 1B -- FETCH OPEN-METEO WEATHER DATA  (batch mode)")
    print(sep)

    df = df.copy()
    df["_lat_g"]    = (df["latitude"]  / GRID_DEG).round() * GRID_DEG
    df["_lon_g"]    = (df["longitude"] / GRID_DEG).round() * GRID_DEG
    df["_date_str"] = df["date"].dt.strftime("%Y-%m-%d")

    unique_locs  = df[["_lat_g", "_lon_g"]].drop_duplicates().reset_index(drop=True)
    unique_dates = df["_date_str"].unique().tolist()
    n_locs    = len(unique_locs)
    n_batches = (n_locs + BATCH_SIZE - 1) // BATCH_SIZE

    print(f"  Unique grid points  : {n_locs}  (at {GRID_DEG} deg ~ {int(GRID_DEG*111)} km)")
    print(f"  Date range          : {min(unique_dates)} -> {max(unique_dates)}")
    print(f"  HTTP batch requests : {n_batches}  ({BATCH_SIZE} locations each)")
    print(f"  Estimated time      : ~{n_batches * 2}-{n_batches * 4} seconds")
    print()

    weather_cache = {}
    n_ok = n_fail = 0

    for batch_idx in range(n_batches):
        chunk = unique_locs.iloc[batch_idx * BATCH_SIZE:(batch_idx + 1) * BATCH_SIZE]
        lats_str = ",".join(f"{lat:.2f}" for lat in chunk["_lat_g"])
        lons_str = ",".join(f"{lon:.2f}" for lon in chunk["_lon_g"])

        print(f"  Batch {batch_idx + 1}/{n_batches}  ({len(chunk)} locations) ...",
              end=" ", flush=True)

        try:
            params = {
                "latitude":        lats_str,
                "longitude":       lons_str,
                "hourly":          ("temperature_2m,relative_humidity_2m,"
                                    "wind_speed_10m,wind_direction_10m,precipitation"),
                "past_days":       10,
                "forecast_days":   1,
                "timezone":        "auto",
                "wind_speed_unit": "kmh",
            }
            resp    = requests.get("https://api.open-meteo.com/v1/forecast",
                                   params=params, timeout=30)
            results = resp.json()
            if isinstance(results, dict):
                results = [results]

            for (_, row_s), result in zip(chunk.iterrows(), results):
                loc_key = f"{row_s['_lat_g']:.2f}_{row_s['_lon_g']:.2f}"
                weather_cache[loc_key] = {}

                if "hourly" not in result:
                    weather_cache[loc_key] = {d: _regional_defaults(row_s["_lat_g"])
                                               for d in unique_dates}
                    n_fail += 1
                    continue

                hourly = result["hourly"]
                times  = pd.to_datetime(hourly["time"])

                for date_str in unique_dates:
                    dmask = times.strftime("%Y-%m-%d") == date_str

                    def _avg(k, m=dmask):
                        vals = [v for v, f in zip(hourly.get(k, []), m)
                                if f and v is not None]
                        return float(np.mean(vals)) if vals else np.nan

                    def _sum(k, m=dmask):
                        vals = [v for v, f in zip(hourly.get(k, []), m)
                                if f and v is not None]
                        return float(np.sum(vals)) if vals else 0.0

                    weather_cache[loc_key][date_str] = {
                        "temperature":       _avg("temperature_2m"),
                        "humidity":          _avg("relative_humidity_2m"),
                        "wind_speed":        _avg("wind_speed_10m"),
                        "wind_direction":    _avg("wind_direction_10m"),
                        "precipitation_24h": _sum("precipitation"),
                    }
                n_ok += 1

            print("OK")
            time.sleep(0.3)

        except Exception as exc:
            print(f"FAILED ({exc}) -- using regional defaults")
            for _, row_s in chunk.iterrows():
                loc_key = f"{row_s['_lat_g']:.2f}_{row_s['_lon_g']:.2f}"
                weather_cache[loc_key] = {d: _regional_defaults(row_s["_lat_g"])
                                           for d in unique_dates}
            n_fail += len(chunk)

    print()
    print(f"  Locations fetched : {n_ok} OK  /  {n_fail} used regional defaults")
    print("  Mapping weather to fire detections ...")

    weather_cols = ["temperature", "humidity", "wind_speed",
                    "wind_direction", "precipitation_24h"]

    def _lookup(lat_g, lon_g, date_str, col):
        loc_key  = f"{lat_g:.2f}_{lon_g:.2f}"
        day_data = weather_cache.get(loc_key, {}).get(date_str)
        if day_data is None:
            day_data = _regional_defaults(lat_g)
        v = day_data.get(col, np.nan)
        return v if v is not None else np.nan

    for col in weather_cols:
        df[col] = [
            _lookup(row["_lat_g"], row["_lon_g"], row["_date_str"], col)
            for _, row in df.iterrows()
        ]

    for col in weather_cols:
        nans = df[col].isna()
        if nans.any():
            df.loc[nans, col] = df.loc[nans, "_lat_g"].apply(
                lambda lat: _regional_defaults(lat).get(col, 0.0)
            )

    T  = df["temperature"]
    RH = df["humidity"]
    df["dew_point"] = (T - ((100 - RH) / 5.0)).clip(-30, T)
    df = df.drop(columns=["_lat_g", "_lon_g", "_date_str"], errors="ignore")
    print("  Weather enrichment complete")
    return df


def _regional_defaults(lat: float) -> dict:
    """
    Seasonal weather defaults by latitude band.
    Used when API call fails. Tuned for South / Central Asia fire season.
    """
    if lat > 28:                           # North India / foothills
        return dict(temperature=32.0, humidity=30.0,
                    wind_speed=15.0, wind_direction=270.0,
                    precipitation_24h=0.0)
    elif lat > 20:                         # Central India (peak fire zone)
        return dict(temperature=38.0, humidity=22.0,
                    wind_speed=20.0, wind_direction=225.0,
                    precipitation_24h=0.0)
    else:                                  # South India / coastal
        return dict(temperature=34.0, humidity=55.0,
                    wind_speed=18.0, wind_direction=200.0,
                    precipitation_24h=0.2)


# ===========================================================================
# STEP 1C — TERRAIN & VEGETATION ENRICHMENT
# ===========================================================================
def enrich_terrain_vegetation(df: pd.DataFrame,
                               seed: int = 42) -> pd.DataFrame:
    """
    Add terrain and vegetation features using regional models for India.

    For higher accuracy, replace these estimates with:
      • Elevation / Slope / Aspect — SRTM 30m via OpenTopography API
      • NDVI                       — MODIS MOD13Q1 via NASA Earthdata
      • Land Cover                 — MCD12Q1 via NASA Earthdata
      • KBDI / Drought Index       — NCEI / IMD (India Met Dept)
    """
    sep = "=" * 65
    print(f"\n{sep}")
    print("  STEP 1C — TERRAIN & VEGETATION ENRICHMENT")
    print(sep)

    rng = np.random.default_rng(seed)
    n   = len(df)
    lat = df["latitude"].values
    lon = df["longitude"].values

    # ── Elevation (metres) ─────────────────────────────────────────────────
    # Himalayan foothills (lat > 28), Deccan plateau, coastal plains
    elev = np.where(lat > 28,
                    np.abs(rng.normal(1000, 500, n)),
           np.where(lat > 20,
                    np.abs(rng.normal(550,  250, n)),
                    np.abs(rng.normal(130,   80, n))))
    df["elevation"] = np.clip(elev, 0, 3500)
    df["slope"]     = rng.uniform(1, 30, n)          # degrees
    df["aspect"]    = rng.uniform(0, 360, n)          # compass degrees

    # ── NDVI & Vegetation ──────────────────────────────────────────────────
    # NE India (dense evergreen), Central India (dry deciduous), rest
    is_ne      = (lat >= 23) & (lon >= 88)
    is_central = (lat >= 18) & (lat <  24) & (lon < 85)

    df["ndvi"] = np.where(
        is_ne,      rng.beta(4.5, 1.5, n) * 0.90,
        np.where(
        is_central, rng.beta(3.0, 2.0, n) * 0.75,
                    rng.beta(2.0, 3.0, n) * 0.65)).clip(0.05, 0.95)

    df["vegetation_density"] = (df["ndvi"] *
                                 rng.uniform(0.70, 1.0, n)).clip(0, 1)

    # Fuel moisture inversely related to humidity & temperature
    df["fuel_moisture"] = (df["humidity"] * 0.38 +
                           rng.normal(0, 3, n)).clip(2, 45)

    # ── Land Cover (MODIS MCD12Q1 classes) ────────────────────────────────
    # 1=Evgr.Needle, 2=Evgr.Broad, 3=Decid.Needle, 4=Decid.Broad,
    # 5=Mixed Forest, 6=Shrub, 7=Open Shrub, 8=Woody Sav, 9=Sav/Grass,
    # 10=Cropland, 11=Urban, 12=Barren
    lc_classes = np.arange(1, 13)
    p_ne      = [0.30, 0.25, 0.10, 0.10, 0.10, 0.05, 0.03, 0.03, 0.02, 0.01, 0.01, 0.00]
    p_central = [0.10, 0.05, 0.10, 0.20, 0.10, 0.15, 0.10, 0.08, 0.07, 0.03, 0.01, 0.01]
    p_other   = [0.08, 0.05, 0.05, 0.10, 0.08, 0.12, 0.12, 0.10, 0.10, 0.10, 0.07, 0.03]
    lc_vals = []
    for i in range(n):
        if is_ne[i]:
            lc_vals.append(rng.choice(lc_classes, p=p_ne))
        elif is_central[i]:
            lc_vals.append(rng.choice(lc_classes, p=p_central))
        else:
            lc_vals.append(rng.choice(lc_classes, p=p_other))
    df["land_cover"] = np.array(lc_vals)

    # ── Drought Indices ────────────────────────────────────────────────────
    # India fire season is typically moisture-stressed
    df["drought_index"] = rng.normal(-2.2, 1.8, n).clip(-8, 4)
    df["kbdi"]          = (rng.beta(3, 2, n) * 800).clip(0, 800)

    # ── Distance Features ──────────────────────────────────────────────────
    df["dist_to_road"]  = rng.exponential(5, n).clip(0, 60)
    df["dist_to_water"] = rng.exponential(10, n).clip(0, 120)

    print(f"  ✓ Terrain & vegetation added for {n:,} fire detections")
    return df


# ===========================================================================
# STEP 1D — GENERATE PROXY LABELS (physics-based, since FIRMS has none)
# ===========================================================================
def generate_proxy_labels(df: pd.DataFrame,
                           class_balance: float = 0.40) -> pd.DataFrame:
    """
    FIRMS data has no ground-truth "did the fire spread?" labels.
    We generate physics-inspired proxy labels using the same weighted
    risk score as the synthetic data generator.

    For production, validate against:
      • NIFC fire perimeter shapefiles  (USA)
      • NFDB (Canada)
      • FSI reports                     (India)
      • Copernicus EMS burnt area maps  (EU)
    """
    sep = "=" * 65
    print(f"\n{sep}")
    print("  STEP 1D — GENERATE PHYSICS-BASED PROXY LABELS")
    print(sep)

    from src.data_generator import LAND_COVER_FLAMMABILITY

    n = len(df)

    frp_n    = np.log1p(df["frp"].values)             / np.log1p(5000)
    temp_n   = (df["temperature"].values - 8)          / 42.0
    hum_inv  = 1.0 - df["humidity"].values             / 100.0
    wind_n   = df["wind_speed"].values                 / 95.0
    drought_n= (-df["drought_index"].values + 8)       / 16.0
    kbdi_n   = df["kbdi"].values                       / 800.0
    slope_n  = df["slope"].values                      / 40.0
    fuel_inv = 1.0 - df["fuel_moisture"].values        / 45.0
    veg      = df["vegetation_density"].values
    land_f   = np.array([LAND_COVER_FLAMMABILITY.get(int(lc), 0.50)
                          for lc in df["land_cover"].values])

    score = (
        0.22 * frp_n    +
        0.18 * hum_inv  +
        0.14 * wind_n   +
        0.12 * temp_n   +
        0.10 * land_f * veg +
        0.08 * drought_n +
        0.06 * kbdi_n   +
        0.05 * slope_n  +
        0.05 * fuel_inv
    )
    rng   = np.random.default_rng(42)
    score = np.clip(score + rng.normal(0, 0.04, n), 0, 1)

    raw_prob  = 1.0 / (1.0 + np.exp(-9.0 * (score - 0.50)))
    threshold = np.quantile(raw_prob, 1 - class_balance)

    df["fire_spread"]        = (raw_prob >= threshold).astype(int)
    df["spread_score"]       = score

    df["burned_area_ha"]     = np.where(
        df["fire_spread"] == 1,
        (rng.lognormal(4.0, 1.4, n) * (1 + frp_n) * (1 + wind_n) * hum_inv
         ).clip(0, 80_000),
        0.0
    )
    df["spread_distance_km"] = np.where(
        df["fire_spread"] == 1,
        ((df["wind_speed"] * 0.12 + frp_n * 8) * hum_inv
         ).clip(0, 60),
        0.0
    )

    pos = df["fire_spread"].mean()
    print(f"  ✓ Labels generated — positive rate (spread): {pos:.1%}")
    print(f"  ✓ Avg burned area (positive): "
          f"{df.loc[df['fire_spread']==1,'burned_area_ha'].mean():.0f} ha")
    return df


# ===========================================================================
# PIPELINE ORCHESTRATOR
# ===========================================================================
def run_pipeline(
    map_key : str  = None,
    bbox    : str  = "68,8,97,37",
    days    : int  = 5,
    source  : str  = "VIIRS_NOAA20_NRT",
    mode    : str  = "firms",
) -> dict:
    t_start = time.time()
    sep     = "=" * 65

    # ──────────────────────────────────────────────────────────────────────
    # STEP 1 — DATA ACQUISITION
    # ──────────────────────────────────────────────────────────────────────
    df = None

    if mode == "firms" and map_key:
        # 1A — Fetch real FIRMS satellite detections
        df = fetch_firms_data(map_key, bbox, days, source)

        if df is not None and len(df) >= 50:
            # 1B — Enrich with real weather
            df = fetch_open_meteo_weather(df)

            # 1C — Add terrain & vegetation estimates
            df = enrich_terrain_vegetation(df)

            # 1D — Generate physics-based proxy labels
            df = generate_proxy_labels(df, class_balance=0.40)

            print(f"\n  ✓ Real FIRMS pipeline ready — {len(df):,} records")

        else:
            print("\n  ⚠ Not enough FIRMS records — falling back to synthetic data")
            df = None

    if df is None:
        # Fallback: synthetic data (original behaviour)
        print(f"\n{sep}")
        print("  STEP 1 — SYNTHETIC DATA GENERATION (fallback)")
        print(sep)
        df = generate_wildfire_dataset(n_samples=9000, seed=42, class_balance=0.40)
        summary = get_data_summary(df)
        print("\n  Dataset Summary:")
        for k, v in summary.items():
            print(f"    {k:<22}: {v}")

    # Save raw data
    raw_path = DATA_DIR / "wildfire_raw.csv"
    df.to_csv(raw_path, index=False)
    print(f"\n  Saved raw data → {raw_path}")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 2 — FEATURE ENGINEERING
    # ──────────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  STEP 2 — FEATURE ENGINEERING")
    print(sep)

    X, y, feature_names = build_feature_matrix(
        df,
        target_col       = "fire_spread",
        add_interactions = True,
        add_polynomials  = True,
    )
    print(f"\n  Engineered feature count : {len(feature_names)}")
    print(f"  Feature preview          : {feature_names[:6]} …")

    X_save = X.copy()
    X_save["fire_spread"] = y.values
    eng_path = DATA_DIR / "wildfire_engineered.csv"
    X_save.to_csv(eng_path, index=False)
    print(f"  Saved engineered data  → {eng_path}")

    # Save feature names so dashboard can align columns exactly
    joblib.dump(feature_names, str(MODELS_DIR / "feature_names.pkl"))
    print(f"  Saved feature names    → {MODELS_DIR / 'feature_names.pkl'}")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 3 — MODEL TRAINING & EVALUATION
    # ──────────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  STEP 3 — MODEL TRAINING & EVALUATION")
    print(sep)

    pipeline_out = build_and_evaluate_models(
        X, y,
        feature_names = feature_names,
        test_size     = 0.20,
        save_dir      = str(MODELS_DIR),
    )

    models   = pipeline_out["models"]
    results  = pipeline_out["results"]
    X_test   = pipeline_out["X_test"]
    y_test   = pipeline_out["y_test"]
    ensemble = pipeline_out["ensemble"]

    ens_metrics = ensemble.evaluate(X_test, y_test)
    results["Ensemble"]["test"].update(ens_metrics)

    table = build_results_table(results)
    print("\n  ── Consolidated Results Table ──")
    print(table.to_string())
    table.to_csv(DATA_DIR / "model_results.csv")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 4 — VISUALISATIONS
    # ──────────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  STEP 4 — GENERATING VISUALISATIONS")
    print(sep)

    best_model = models[2]   # LightGBM

    plots = [
        ("01_data_overview.png",         "Data Overview",
         lambda: plot_data_overview(df, save_path=str(PLOTS_DIR / "01_data_overview.png"))),
        ("02_feature_distributions.png", "Feature Distributions",
         lambda: plot_feature_distributions(df, save_path=str(PLOTS_DIR / "02_feature_distributions.png"))),
        ("03_cv_summary.png",            "CV Summary",
         lambda: plot_cv_summary(results, save_path=str(PLOTS_DIR / "03_cv_summary.png"))),
        ("04_model_performance.png",     "Model Performance",
         lambda: plot_model_performance(results, save_path=str(PLOTS_DIR / "04_model_performance.png"))),
        ("05_feature_importance.png",    "Feature Importance",
         lambda: plot_feature_importance(results, top_n=15, save_path=str(PLOTS_DIR / "05_feature_importance.png"))),
        ("06_confusion_matrices.png",    "Confusion Matrices",
         lambda: plot_confusion_matrices(results, save_path=str(PLOTS_DIR / "06_confusion_matrices.png"))),
        ("07_spread_probability_map.png","Spread Probability Map",
         lambda: plot_spread_probability_map(df, best_model, X, save_path=str(PLOTS_DIR / "07_spread_probability_map.png"))),
        ("08_summary_dashboard.png",     "Summary Dashboard",
         lambda: plot_summary_dashboard(df, results, save_path=str(PLOTS_DIR / "08_summary_dashboard.png"))),
    ]

    for i, (fname, label, fn) in enumerate(plots, 1):
        print(f"  Rendering {i}/{len(plots)}: {label} …")
        try:
            fn()
        except Exception as e:
            print(f"  ⚠ Skipped {fname}: {e}")

    # ──────────────────────────────────────────────────────────────────────
    # STEP 5 — REPORT
    # ──────────────────────────────────────────────────────────────────────
    print(f"\n{sep}")
    print("  STEP 5 — GENERATING REPORT")
    print(sep)

    data_source = (f"NASA FIRMS ({source}, bbox={bbox}, days={days})"
                   if mode == "firms" and map_key
                   else "Synthetic (physics-based generator)")

    report      = _build_report(df, results, feature_names, models, data_source)
    rpt_path    = BASE_DIR / "outputs" / "wildfire_prediction_report.txt"
    rpt_path.write_text(report)
    print(f"  Saved → {rpt_path}")

    # ── Done ──────────────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    n_plots = len(list(PLOTS_DIR.glob("*.png")))
    n_mdls  = len(list(MODELS_DIR.glob("*.pkl")))
    n_csvs  = len(list(DATA_DIR.glob("*.csv")))

    print(f"\n{sep}")
    print(f"  PIPELINE COMPLETE  ({elapsed:.1f}s)")
    print(sep)
    print(f"\n  Data source : {data_source}")
    print(f"  Records     : {len(df):,}")
    print(f"  Features    : {len(feature_names)}")
    print(f"\n  outputs/plots/  — {n_plots} figures")
    print(f"  outputs/models/ — {n_mdls} model files")
    print(f"  outputs/data/   — {n_csvs} CSV files")
    print(f"\n  Launch dashboard:")
    print(f"    streamlit run dashboard.py\n")

    return {**pipeline_out, "df": df, "feature_names": feature_names}


# ===========================================================================
# TEXT REPORT
# ===========================================================================
def _build_report(df, results, feature_names, models, data_source) -> str:
    w  = 65
    ln = []

    ln += [
        "=" * w,
        "  WILDFIRE SPREAD PREDICTION — PROJECT REPORT",
        "=" * w, "",
        "DATA SOURCE",
        "-" * w,
        f"  {data_source}", "",
        "DATASET SUMMARY",
        "-" * w,
        f"  Total records       : {len(df):,}",
        f"  Fire spread (1)     : {df['fire_spread'].sum():,}  ({df['fire_spread'].mean():.1%})",
        f"  No spread (0)       : {(df['fire_spread']==0).sum():,}  ({1-df['fire_spread'].mean():.1%})",
        f"  Engineered features : {len(feature_names)}",
        f"  Avg FRP             : {df['frp'].mean():.1f} MW",
        f"  Avg temperature     : {df['temperature'].mean():.1f} °C",
        f"  Avg wind speed      : {df['wind_speed'].mean():.1f} km/h",
        f"  Avg humidity        : {df['humidity'].mean():.1f} %",
        "",
        "MODEL RESULTS (TEST SET — 20% hold-out)",
        "-" * w,
    ]

    fmt = "  {:<18} {:>8} {:>8} {:>8} {:>8} {:>8}"
    ln.append(fmt.format("Model", "Accuracy", "AUC-ROC", "F1",
                          "Precision", "Recall"))
    ln.append("  " + "-" * 56)
    for name, res in results.items():
        t = res.get("test", {})
        ln.append(fmt.format(
            name,
            f"{t.get('accuracy',  0):.4f}",
            f"{t.get('auc_roc',   0):.4f}",
            f"{t.get('f1',        0):.4f}",
            f"{t.get('precision', 0):.4f}",
            f"{t.get('recall',    0):.4f}",
        ))

    ln += ["", "CROSS-VALIDATION (5-fold, train set)", "-" * w]
    fmt2 = "  {:<18} {:>18} {:>10} {:>10}"
    ln.append(fmt2.format("Model", "CV AUC (mean±std)", "CV F1", "CV Acc"))
    ln.append("  " + "-" * 56)
    for name, res in results.items():
        if "cv" not in res:
            continue
        cv = res["cv"]
        ln.append(fmt2.format(
            name,
            f"{cv['auc_mean']:.4f} ± {cv['auc_std']:.4f}",
            f"{cv['f1_mean']:.4f}",
            f"{cv['acc_mean']:.4f}",
        ))

    ln += ["", "TOP 15 FEATURES (LightGBM)", "-" * w]
    fi = results.get("LightGBM", {}).get("feature_importance", None)
    if fi is not None and not fi.empty:
        for _, row in fi.head(15).iterrows():
            ln.append(f"  {row['feature']:<35} {row['importance_pct']:>6.2f}%")

    ln += [
        "", "TECH STACK", "-" * w,
        "  Language  : Python 3.10+",
        "  Models    : RandomForest · XGBoost · LightGBM · Ensemble",
        "  Weather   : Open-Meteo API (free, no key)",
        "  Satellite : NASA FIRMS VIIRS/MODIS API",
        "  Vis       : Matplotlib · Seaborn",
        "  Dashboard : Streamlit",
        "", "=" * w,
    ]
    return "\n".join(ln)


# ===========================================================================
# CLI ENTRY POINT
# ===========================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wildfire Spread Predictor — NASA FIRMS + Open-Meteo"
    )
    parser.add_argument(
        "--map_key", type=str, default=None,
        help="NASA FIRMS MAP_KEY  (get at firms.modaps.eosdis.nasa.gov/api/map_key/)"
    )
    parser.add_argument(
        "--bbox", type=str, default="68,8,97,37",
        help="Bounding box  west,south,east,north  (default: India)"
    )
    parser.add_argument(
        "--days", type=int, default=5,
        help="Number of days of fire data to fetch (VIIRS: 1-5, MODIS: 1-10, default: 5)"
    )
    parser.add_argument(
        "--source", type=str, default="VIIRS_NOAA20_NRT",
        choices=["VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT", "MODIS_NRT"],
        help="Satellite source (default: VIIRS_NOAA20_NRT)"
    )
    parser.add_argument(
        "--mode", type=str, default="firms",
        choices=["firms", "synthetic"],
        help="'firms' = real NASA data | 'synthetic' = generated data (default: firms)"
    )

    args = parser.parse_args()

    run_pipeline(
        map_key = args.map_key,
        bbox    = args.bbox,
        days    = args.days,
        source  = args.source,
        mode    = args.mode,
    )
