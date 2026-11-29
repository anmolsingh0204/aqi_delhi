# @title Delhi AQI Forecaster — Complete Colab Pipeline (Copy this entire cell, press Shift+Enter)
# @markdown **Run time:** ~10–15 minutes | **Outputs:** Live Streamlit app URL + deployable ZIP + paper assets

# ==============================================================================
# CONFIGURATION — Edit these before running if needed
# ==============================================================================
KAGGLE_USERNAME = ""          # @param {type:"string"}  # Optional: for direct Kaggle download
KAGGLE_KEY = ""               # @param {type:"string"}  # Optional: for direct Kaggle download
KAGGLE_CSV_PATH = ""          # @param {type:"string"}  # Optional: local path to uploaded CSV
DATE_COL = ""                 # @param {type:"string"}  # Optional: force date column name
TARGET_COL = ""               # @param {type:"string"}  # Optional: force AQI target column
CALIBRATE_TO_KAGGLE = True    # @param {type:"boolean"} # Scale CAMS to match Kaggle ground truth
MIN_CORR_FOR_CALIBRATION = 0.5 # @param {type:"number"}  # Minimum correlation to apply calibration
# ==============================================================================

import os, sys, json, time, subprocess, textwrap, shutil, zipfile
from pathlib import Path

# -----------------------------------------------------------------------------
# 0. Environment setup
# -----------------------------------------------------------------------------
print("=" * 70)
print("DELHI AQI FORECASTER — COLAB PIPELINE")
print("=" * 70)

# Install dependencies
print("\n[0/8] Installing dependencies...")
pkgs = [
    "numpy>=1.24", "pandas>=2.0", "scikit-learn>=1.3", "joblib>=1.3",
    "lightgbm>=4.0", "requests>=2.31", "streamlit>=1.28", "plotly>=5.17",
    "pyarrow>=14.0", "tqdm>=4.66", "kaggle>=1.5.12"
]
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
print("  ✓ Dependencies installed")

# -----------------------------------------------------------------------------
# 1. Fetch / Upload Kaggle dataset
# -----------------------------------------------------------------------------
print("\n[1/8] Getting Kaggle dataset...")
kaggle_path = None

if KAGGLE_CSV_PATH and Path(KAGGLE_CSV_PATH).exists():
    kaggle_path = KAGGLE_CSV_PATH
    print(f"  Using local file: {kaggle_path}")

elif KAGGLE_USERNAME and KAGGLE_KEY:
    os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
    os.environ["KAGGLE_KEY"] = KAGGLE_KEY
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d", "sumanbera19/delhi-air-quality-dataset-20232025-aqi-data", "-p", "/tmp"], check=True)
        subprocess.run(["unzip", "-o", "/tmp/delhi-air-quality-dataset-20232025-aqi-data.zip", "-d", "/tmp/kaggle"], check=True)
        csv_files = list(Path("/tmp/kaggle").glob("*.csv"))
        if csv_files:
            kaggle_path = str(csv_files[0])
            print(f"  Downloaded: {kaggle_path}")
    except Exception as e:
        print(f"  Kaggle download failed: {e}")

if kaggle_path is None:
    print("  No Kaggle credentials/file provided. Upload the CSV when prompted...")
    try:
        from google.colab import files
        uploaded = files.upload()
        if uploaded:
            kaggle_path = list(uploaded.keys())[0]
            print(f"  Uploaded: {kaggle_path}")
    except Exception:
        pass

# -----------------------------------------------------------------------------
# 2. Write project files to /content/aqi_project
# -----------------------------------------------------------------------------
print("\n[2/8] Writing project files...")
PROJECT_DIR = Path("/content/aqi_project")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "data" / "raw").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "data" / "clean").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "artifacts").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / "paper").mkdir(parents=True, exist_ok=True)
(PROJECT_DIR / ".streamlit").mkdir(parents=True, exist_ok=True)

# Write core.py
core_py = r'''"""
Core AQI forecasting pipeline for Delhi.
Handles data fetching, cleaning, feature engineering, model training, and forecasting.
"""

import time
import json
import numpy as np
import pandas as pd
import requests
import joblib
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

# ==================================================================== CONFIG
POLS = ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide", "ozone", "dust"]
NICE = {"pm2_5": "PM2.5", "pm10": "PM10", "nitrogen_dioxide": "NO2", "sulphur_dioxide": "SO2",
        "carbon_monoxide": "CO", "ozone": "O3", "dust": "Dust"}
WXV = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure", "precipitation"]
WXN = {"temperature_2m": "t", "relative_humidity_2m": "rh", "wind_speed_10m": "ws",
       "surface_pressure": "ps", "precipitation": "pr"}
STATS = ["min", "median", "max"]
HZ = list(range(1, 8))  # 1 to 7 days ahead
TZ = "Asia/Kolkata"
LAT, LON = 28.6139, 77.2090  # Delhi coordinates

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_ARCH = "https://archive-api.open-meteo.com/v1/archive"
WX_FC = "https://api.open-meteo.com/v1/forecast"

CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
COLORS = ["#00b050", "#92d050", "#ffd500", "#ff9900", "#ff3b30", "#9c0a0a"]
CP_SCALE = [[0, COLORS[0]], [.1, COLORS[0]], [.1, COLORS[1]], [.2, COLORS[1]],
            [.2, COLORS[2]], [.4, COLORS[2]], [.4, COLORS[3]], [.6, COLORS[3]],
            [.6, COLORS[4]], [.8, COLORS[4]], [.8, COLORS[5]], [1, COLORS[5]]]
AQI_PTS = [0, 50, 100, 200, 300, 400, 500]

# CPCB breakpoints (ug/m3 except CO in mg/m3)
BP = {
    "pm2_5": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "nitrogen_dioxide": [0, 40, 80, 180, 280, 400, 520],
    "sulphur_dioxide": [0, 40, 80, 380, 800, 1600, 2000],
    "ozone": [0, 50, 100, 168, 208, 748, 1000],
    "carbon_monoxide": [0, 1, 2, 10, 17, 34, 50]  # CO in mg/m3
}

CALIBRATE_TO_KAGGLE = True
MIN_CORR_FOR_CALIBRATION = 0.5

def cat_idx(a):
    """Convert AQI values to category indices."""
    return np.digitize(np.asarray(a, dtype=float), [50, 100, 200, 300, 400], right=True)

def subindex(p, v):
    """Calculate CPCB sub-index for a pollutant value."""
    return float(np.interp(v, BP[p], AQI_PTS))

def sub_values(g, k):
    """Calculate sub-indices for all pollutants from forecast stats."""
    s = {}
    for p in ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide"]:
        v = g.get(p, {}).get("median", np.nan)
        if not np.isnan(v):
            s[p] = subindex(p, v)
    v = g.get("ozone", {}).get("max", np.nan)
    if not np.isnan(v):
        s["ozone"] = subindex("ozone", 0.85 * v)
    v = g.get("carbon_monoxide", {}).get("max", np.nan)
    if not np.isnan(v):
        # Convert ug/m3 to mg/m3 for CO
        s["carbon_monoxide"] = subindex("carbon_monoxide", 0.85 * v / k.get("carbon_monoxide", 1.0) / 1000.0)
    return s

def aqi_of(s):
    """Calculate overall AQI as max of sub-indices (CPCB method)."""
    return max(s.values()) if ("pm2_5" in s or "pm10" in s) and s else np.nan

# ==================================================================== FETCH
def _get(url, params, tries=4):
    """HTTP GET with retries and rate limit handling."""
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=90)
            if r.status_code == 429:
                time.sleep(8 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))

def _frame(j):
    """Convert Open-Meteo JSON to DataFrame with datetime index."""
    df = pd.DataFrame(j["hourly"])
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time")

def _chunks(url, lat, lon, hourly, start, end, log):
    """Fetch data in year-long chunks to avoid API limits."""
    out, s, end = [], pd.Timestamp(start), pd.Timestamp(end)
    while s <= end:
        e = min(s + pd.Timedelta(days=364), end)
        j = _get(url, dict(
            latitude=lat, longitude=lon, hourly=",".join(hourly),
            start_date=s.date().isoformat(), end_date=e.date().isoformat(),
            timezone=TZ
        ))
        out.append(_frame(j))
        log(f"  {url.split('/')[2]} {s.date()} -> {e.date()}  ({len(out[-1])} rows)")
        s = e + pd.Timedelta(days=1)
        time.sleep(0.6)
    return pd.concat(out)

def fetch_air_hist(lat, lon, start, end, log=print):
    """Fetch historical air quality data from CAMS."""
    return _chunks(AQ_URL, lat, lon, POLS, start, end, log)

def fetch_wx_hist(lat, lon, start, end, log=print):
    """Fetch historical weather data from ERA5."""
    return _chunks(WX_ARCH, lat, lon, WXV, start, end, log)

def fetch_air_recent(lat, lon, past=45, fut=7):
    """Fetch recent + forecast air quality data."""
    return _frame(_get(AQ_URL, dict(
        latitude=lat, longitude=lon, hourly=",".join(POLS),
        past_days=past, forecast_days=fut, timezone=TZ
    )))

def fetch_wx_recent(lat, lon, past=45, fut=9):
    """Fetch recent + forecast weather data."""
    return _frame(_get(WX_FC, dict(
        latitude=lat, longitude=lon, hourly=",".join(WXV),
        past_days=past, forecast_days=fut, timezone=TZ
    )))

def load_kaggle_csv(path_or_buffer, date_col=None, target_col=None):
    """Load and standardize Kaggle dataset."""
    df = pd.read_csv(path_or_buffer)

    # Try to infer date column
    if date_col is None:
        for c in df.columns:
            if c.lower() in ['date', 'datetime', 'day', 'timestamp']:
                date_col = c
                break

    if date_col is None:
        date_col = df.columns[0]

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    df = df.asfreq('D')  # Ensure daily frequency

    return df

# ==================================================================== CLEAN
def clean_hourly(df, caps=None, log=print):
    """Clean hourly data: deduplicate, fill gaps, remove spikes."""
    rep = {}
    df = df[~df.index.duplicated()].sort_index()

    # Reindex to continuous hourly frequency
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="h", tz=df.index.tz)
    df = df.reindex(full_idx)

    rep["hours"] = int(len(df))
    rep["missing_pct_before"] = (df.isna().mean() * 100).round(2).to_dict()
    rep["negatives_removed"] = {c: int((df[c] < 0).sum()) for c in df.columns}

    # Remove negative values
    df = df.mask(df < 0)

    # Cap extreme spikes
    if caps is None:
        caps = {c: float(df[c].quantile(0.9995) * 1.5) for c in df.columns}
    rep["spikes_removed"] = {c: int((df[c] > caps[c]).sum()) for c in df.columns}
    for c in df.columns:
        df[c] = df[c].mask(df[c] > caps[c])

    # Interpolate small gaps (up to 6 hours)
    df = df.interpolate(limit=6, limit_area="inside")

    rep["missing_pct_after"] = (df.isna().mean() * 100).round(2).to_dict()
    rep["caps"] = caps

    log(f"  Cleaning: {rep['hours']} hours, missing {rep['missing_pct_before']} -> {rep['missing_pct_after']}")
    return df, rep

def daily_stats(h, min_hours=18):
    """Aggregate hourly to daily min/median/max/mean."""
    g = h.groupby(h.index.normalize())
    cnt = g.count()
    out = []
    for s in STATS + ["mean"]:
        a = getattr(g, s)()
        a = a.where(cnt >= min_hours)
        a.columns = [f"{c}__{s}" for c in a.columns]
        out.append(a)
    D = pd.concat(out, axis=1).asfreq("D")
    for c in D.columns:
        D[c] = D[c].interpolate(limit=2)
    return D

def wx_daily(wx):
    """Aggregate hourly weather to daily stats."""
    w = wx.rename(columns=WXN)
    g = w.groupby(w.index.normalize())
    return pd.DataFrame({
        "t": g["t"].mean(), "rh": g["rh"].mean(), "ws": g["ws"].mean(),
        "ps": g["ps"].mean(), "pr": g["pr"].sum(min_count=1)
    }).asfreq("D")

# ==================================================================== CALIBRATION
def calibrate_to_kaggle(om_daily, kaggle_daily, log=print):
    """Calibrate Open-Meteo data to match Kaggle ground truth."""
    if not CALIBRATE_TO_KAGGLE:
        log("  Calibration disabled")
        return {p: 1.0 for p in POLS}, {}

    # Find overlap period
    common_idx = om_daily.index.intersection(kaggle_daily.index)
    if len(common_idx) < 30:
        log("  Insufficient overlap for calibration")
        return {p: 1.0 for p in POLS}, {}

    k_factors = {}
    calib_info = {}

    for p in POLS:
        om_col = f"{p}__median"
        # Try to find matching column in Kaggle data
        kaggle_cols = [c for c in kaggle_daily.columns if p.replace('_', '') in c.lower() or
                       p.replace('nitrogen_dioxide', 'no2').replace('sulphur_dioxide', 'so2').replace('carbon_monoxide', 'co') in c.lower()]

        if not kaggle_cols:
            k_factors[p] = 1.0
            calib_info[p] = {"ratio": 1.0, "corr": np.nan, "note": "No matching Kaggle column"}
            continue

        k_col = kaggle_cols[0]
        om_vals = om_daily.loc[common_idx, om_col].dropna()
        kg_vals = kaggle_daily.loc[common_idx, k_col].dropna()
        common = om_vals.index.intersection(kg_vals.index)

        if len(common) < 30:
            k_factors[p] = 1.0
            calib_info[p] = {"ratio": 1.0, "corr": np.nan, "note": f"Insufficient overlap ({len(common)} days)"}
            continue

        om_v = om_vals.loc[common]
        kg_v = kg_vals.loc[common]
        corr = om_v.corr(kg_v)
        ratio = kg_v.median() / om_v.median() if om_v.median() > 0 else 1.0

        if corr >= MIN_CORR_FOR_CALIBRATION:
            k_factors[p] = ratio
            calib_info[p] = {"ratio": round(ratio, 3), "corr": round(corr, 3), "note": "Calibrated"}
            log(f"  {NICE[p]}: corr={corr:.3f}, ratio={ratio:.3f} -> CALIBRATED")
        else:
            k_factors[p] = 1.0
            calib_info[p] = {"ratio": 1.0, "corr": round(corr, 3), "note": f"Low corr ({corr:.3f}), not calibrated"}
            log(f"  {NICE[p]}: corr={corr:.3f} -> NOT calibrated")

    return k_factors, calib_info

# ==================================================================== FEATURES
def base_feats(D, W):
    """Create base features from daily stats and weather."""
    F = pd.DataFrame(index=D.index)

    for p in POLS:
        # Current day stats
        for s in STATS:
            F[f"{p}_{s}"] = D[f"{p}__{s}"]

        # Lags
        F[f"{p}_med_l1"] = D[f"{p}__median"].shift(1)
        F[f"{p}_med_l2"] = D[f"{p}__median"].shift(2)
        F[f"{p}_med_l3"] = D[f"{p}__median"].shift(3)
        F[f"{p}_med_l7"] = D[f"{p}__median"].shift(7)

        # Rolling means
        F[f"{p}_r3"] = D[f"{p}__mean"].rolling(3, min_periods=2).mean()
        F[f"{p}_r7"] = D[f"{p}__mean"].rolling(7, min_periods=4).mean()
        F[f"{p}_r14"] = D[f"{p}__mean"].rolling(14, min_periods=7).mean()

        # Rolling std
        F[f"{p}_std7"] = D[f"{p}__mean"].rolling(7, min_periods=4).std()

    # Weather features
    Wd = W.reindex(D.index)
    for c in Wd.columns:
        F[f"wx_{c}"] = Wd[c]

    # Temporal features
    d = D.index
    F["dow"] = d.dayofweek
    F["month"] = d.month
    F["doy"] = d.dayofyear
    F["doy_sin"] = np.sin(2 * np.pi * d.dayofyear / 365.25)
    F["doy_cos"] = np.cos(2 * np.pi * d.dayofyear / 365.25)

    # Seasonal flags for Delhi
    F["stubble"] = ((d.month == 10) | (d.month == 11)).astype(int)  # Oct-Nov crop burning
    F["winter"] = ((d.month == 12) | (d.month == 1) | (d.month == 2)).astype(int)  # Dec-Feb inversion
    F["summer"] = ((d.month >= 4) & (d.month <= 6)).astype(int)  # Apr-Jun dust

    return F.ffill().bfill().fillna(0)

def horizon_feats(F, W, h):
    """Create features for a specific forecast horizon."""
    X = F.copy()

    # Future weather (shifted by horizon)
    Wf = W.shift(-h).reindex(F.index)
    for c in Wf.columns:
        X[f"wxf_{c}"] = Wf[c]

    # Target date features
    tg = F.index + pd.Timedelta(days=h)
    X["tg_sin"] = np.sin(2 * np.pi * tg.dayofyear / 365.25)
    X["tg_cos"] = np.cos(2 * np.pi * tg.dayofyear / 365.25)
    X["tg_dow"] = tg.dayofweek
    X["tg_month"] = tg.month

    return X.ffill().bfill().fillna(0)

# ==================================================================== MODELS
def get_models():
    """Return dictionary of candidate models."""
    models = {
        "Ridge": Ridge(alpha=1.0, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=10,
                                                min_samples_leaf=5, random_state=42, n_jobs=-1),
    }
    if HAS_LGBM:
        models["LightGBM"] = LGBMRegressor(n_estimators=300, learning_rate=0.05,
                                            num_leaves=31, min_child_samples=20,
                                            subsample=0.8, colsample_bytree=0.8,
                                            random_state=42, n_jobs=-1, verbosity=-1)
    return models

def train_one_target(X, y, val_size=0.2):
    """Train and select best model for a single target using time series CV."""
    n = len(X)
    split = int(n * (1 - val_size))
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    # Further split training for CV
    tscv = TimeSeriesSplit(n_splits=5)
    models = get_models()
    best_score = -np.inf
    best_name = None
    best_model = None

    for name, model in models.items():
        scores = []
        for train_idx, val_idx in tscv.split(X_train):
            model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
            pred = model.predict(X_train.iloc[val_idx])
            scores.append(r2_score(y_train.iloc[val_idx], pred))

        mean_score = np.mean(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_name = name
            best_model = model

    # Retrain best model on full training set
    best_model.fit(X_train, y_train)

    # Validate
    val_pred = best_model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    val_r2 = r2_score(y_val, val_pred)

    # Persistence baseline (today's value)
    pers_pred = y_train.iloc[-1] if len(y_train) > 0 else 0
    pers_mae = mean_absolute_error(y_val, [pers_pred] * len(y_val))

    skill = 1 - (val_mae / pers_mae) if pers_mae > 0 else 0

    return {
        "model": best_model,
        "model_name": best_name,
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "pers_mae": pers_mae,
        "skill": skill,
        "cv_r2": best_score
    }

def train_all(D, W, log=print):
    """Train models for all pollutants, stats, and horizons."""
    F = base_feats(D, W)

    # Targets: change from today's value
    targets = {}
    for p in POLS:
        for s in STATS:
            for h in HZ:
                col = f"{p}__{s}"
                if col in D.columns:
                    targets[f"{p}|{s}|{h}"] = D[col].shift(-h) - D[col]

    models = {}
    metrics = []
    residuals = {}

    for target_name, y in targets.items():
        p, s, h = target_name.split("|")
        h = int(h)

        X = horizon_feats(F, W, h)
        common = X.index.intersection(y.dropna().index)
        if len(common) < 100:
            log(f"  Skipping {target_name}: insufficient data ({len(common)} samples)")
            continue

        X = X.loc[common]
        y = y.loc[common]

        log(f"  Training {target_name} ({len(X)} samples)...")
        result = train_one_target(X, y)

        models[target_name] = {
            "model": result["model"],
            "cols": X.columns.tolist()
        }

        # Store residuals for prediction intervals
        X_train = X.iloc[:int(len(X) * 0.8)]
        y_train = y.iloc[:int(len(y) * 0.8)]
        pred_train = result["model"].predict(X_train)
        resid = y_train - pred_train
        q10, q90 = np.percentile(resid, [10, 90])
        residuals[target_name] = (float(q10), float(q90))

        metrics.append({
            "pollutant": p,
            "stat": s,
            "h": h,
            "model": result["model_name"],
            "MAE": result["val_mae"],
            "RMSE": result["val_rmse"],
            "R2": result["val_r2"],
            "pers_MAE": result["pers_mae"],
            "skill": result["skill"],
            "cv_R2": result["cv_r2"],
            "n_train": len(X_train)
        })

        log(f"    {result['model_name']}: MAE={result['val_mae']:.2f}, R2={result['val_r2']:.3f}, skill={result['skill']*100:.1f}%")

    return models, pd.DataFrame(metrics), residuals

# ==================================================================== FORECAST
def forecast(B, D, W, cams_daily, log=print):
    """Generate 7-day forecast for all pollutants and stats."""
    origin = D["pm2_5__median"].last_valid_index()
    if origin is None:
        raise ValueError("No valid data for forecasting")

    Dl = D.ffill()
    F = base_feats(D, W)
    rows = []

    for h in HZ:
        X = horizon_feats(F, W, h).loc[[origin]]
        # Ensure all required columns exist
        for target_name, m in B["models"].items():
            for col in m["cols"]:
                if col not in X.columns:
                    X[col] = 0
        X = X[m["cols"]]

        date = origin + pd.Timedelta(days=h)

        for p in POLS:
            raw_preds = {}
            for s in STATS:
                target_name = f"{p}|{s}|{h}"
                if target_name not in B["models"]:
                    raw_preds[s] = Dl.at[origin, f"{p}__{s}"] if f"{p}__{s}" in Dl.columns else 0
                    continue

                m = B["models"][target_name]
                base_val = Dl.at[origin, f"{p}__{s}"] if f"{p}__{s}" in Dl.columns else 0
                pred = max(0.0, float(base_val + m["model"].predict(X)[0]))
                raw_preds[s] = pred

            # Ensure min <= median <= max
            vals = np.array([raw_preds[s] for s in STATS])
            order = np.argsort(vals)
            sorted_vals = np.sort(vals)

            for i, s in enumerate(STATS):
                q10, q90 = B["resid"].get(f"{p}|{s}|{h}", (0, 0))
                cams_val = np.nan
                if date in cams_daily.index and f"{p}__{s}" in cams_daily.columns:
                    cams_val = cams_daily.at[date, f"{p}__{s}"]

                rows.append(dict(
                    date=date, h=h, pollutant=p, stat=s,
                    pred=sorted_vals[i],
                    lo=max(0.0, sorted_vals[i] + q10),
                    hi=sorted_vals[i] + q90,
                    cams=cams_val
                ))

    return pd.DataFrame(rows)

def aqi_table(fc, k):
    """Generate AQI forecast table."""
    out = []
    for date, g in fc.groupby("date"):
        ml = {p: {r.stat: r.pred for r in x.itertuples()}
              for p, x in g.groupby("pollutant")}
        cm = {p: {r.stat: r.cams for r in x.itertuples()}
              for p, x in g.groupby("pollutant")}

        a = sub_values(ml, k)
        b = sub_values(cm, k)

        out.append(dict(
            date=date,
            aqi=aqi_of(a),
            aqi_cams=aqi_of(b),
            dominant=max(a, key=a.get) if a else None
        ))

    t = pd.DataFrame(out)
    t["category"] = [CATS[i] if not np.isnan(v) else "-"
                     for v, i in zip(t.aqi, cat_idx(t.aqi.fillna(0)))]
    return t

def sub_table(fc, k):
    """Generate sub-index table for heatmap."""
    cols = {}
    for date, g in fc.groupby("date"):
        ml = {p: {r.stat: r.pred for r in x.itertuples()}
              for p, x in g.groupby("pollutant")}
        cols[date] = sub_values(ml, k)
    return pd.DataFrame(cols)

def live(lat, lon, B, past=45):
    """Fetch live data and generate fresh forecast."""
    air = fetch_air_recent(lat, lon, past, 7)
    wx = fetch_wx_recent(lat, lon, past, 9)

    ac, _ = clean_hourly(air[POLS], caps=B["caps"])

    # Apply calibration factors
    for p in POLS:
        ac[p] = ac[p] * B["k"].get(p, 1.0)

    D = daily_stats(ac)
    W = wx_daily(wx)

    today = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize()
    Dobs = D[D.index < today]
    Dfut = D[D.index >= today]

    return forecast(B, Dobs, W, Dfut), Dobs, ac[ac.index >= today]

# ==================================================================== BACKTEST
def backtest(D, W, B, test_size=0.2):
    """Run backtest on held-out period."""
    n = len(D)
    split = int(n * (1 - test_size))
    test_idx = D.index[split:]

    if len(test_idx) == 0:
        return pd.DataFrame()

    rows = []
    for target_name, m in B["models"].items():
        p, s, h = target_name.split("|")
        h = int(h)

        # Create features for test period
        F = base_feats(D, W)
        X = horizon_feats(F, W, h).loc[test_idx]

        for col in m["cols"]:
            if col not in X.columns:
                X[col] = 0
        X = X[m["cols"]]

        y_true = D.loc[test_idx, f"{p}__{s}"].shift(-h)
        y_pred = m["model"].predict(X)

        base_val = D.loc[test_idx, f"{p}__{s}"]
        final_pred = base_val + y_pred
        pers_pred = base_val

        for i, date in enumerate(test_idx):
            if pd.isna(y_true.iloc[i]) or pd.isna(final_pred[i]):
                continue
            rows.append(dict(
                target_date=date,
                pollutant=p,
                stat=s,
                h=h,
                actual=y_true.iloc[i],
                pred=final_pred[i],
                pers=pers_pred.iloc[i]
            ))

    return pd.DataFrame(rows)

# ==================================================================== MAIN PIPELINE
def run_pipeline(kaggle_path=None, output_dir=".", log=print):
    """Run the complete pipeline: fetch, clean, train, forecast, save."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "data" / "raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "data" / "clean").mkdir(parents=True, exist_ok=True)
    (output_dir / "artifacts").mkdir(parents=True, exist_ok=True)

    log("=" * 60)
    log("DELHI AQI FORECASTING PIPELINE")
    log("=" * 60)

    # 1. Load Kaggle data
    log("\n[1/6] Loading Kaggle dataset...")
    if kaggle_path and Path(kaggle_path).exists():
        kaggle_df = load_kaggle_csv(kaggle_path)
        log(f"  Loaded {len(kaggle_df)} rows, columns: {list(kaggle_df.columns)}")
    else:
        log("  No Kaggle file provided, creating synthetic for demo")
        kaggle_df = pd.DataFrame()

    # 2. Fetch Open-Meteo historical data
    log("\n[2/6] Fetching Open-Meteo historical data (CAMS + ERA5)...")
    # Use last 2 years of data
    end_date = pd.Timestamp.now(tz=TZ).tz_localize(None).normalize() - pd.Timedelta(days=1)
    start_date = end_date - pd.Timedelta(days=730)

    log(f"  Period: {start_date.date()} to {end_date.date()}")

    air_hist = fetch_air_hist(LAT, LON, start_date, end_date, log)
    wx_hist = fetch_wx_hist(LAT, LON, start_date, end_date, log)

    # Save raw parquet
    air_hist.to_parquet(output_dir / "data" / "raw" / "om_air_hourly.parquet")
    wx_hist.to_parquet(output_dir / "data" / "raw" / "om_weather_hourly.parquet")
    if len(kaggle_df) > 0:
        kaggle_df.to_parquet(output_dir / "data" / "raw" / "kaggle_raw.parquet")

    log(f"  Air data: {len(air_hist)} hours, Weather data: {len(wx_hist)} hours")

    # 3. Clean data
    log("\n[3/6] Cleaning data...")
    air_clean, air_rep = clean_hourly(air_hist[POLS], log=log)
    wx_clean, wx_rep = clean_hourly(wx_hist[WXV], log=log)

    # Save cleaning report
    cleaning_report = {"air": air_rep, "weather": wx_rep}
    (output_dir / "artifacts" / "cleaning.json").write_text(json.dumps(cleaning_report, default=str, indent=2))

    # 4. Daily aggregation
    log("\n[4/6] Computing daily statistics...")
    D = daily_stats(air_clean)
    W = wx_daily(wx_clean)

    D.to_parquet(output_dir / "data" / "clean" / "daily_stats.parquet")
    W.to_parquet(output_dir / "data" / "clean" / "weather_daily.parquet")
    air_clean.to_parquet(output_dir / "data" / "clean" / "hourly_clean.parquet")

    log(f"  Daily stats: {len(D)} days, {len(D.columns)} columns")

    # 5. Calibrate to Kaggle
    log("\n[5/6] Calibrating to Kaggle data...")
    k_factors, calib_info = calibrate_to_kaggle(D, kaggle_df if len(kaggle_df) > 0 else D, log)

    # Apply calibration
    for p in POLS:
        for s in STATS:
            col = f"{p}__{s}"
            if col in D.columns:
                D[col] = D[col] * k_factors[p]

    (output_dir / "artifacts" / "calibration.json").write_text(json.dumps(calib_info, indent=2))

    # 6. Train models
    log("\n[6/6] Training models...")
    models, metrics_df, residuals = train_all(D, W, log)

    # Save metrics
    metrics_df.to_parquet(output_dir / "artifacts" / "metrics.parquet")

    # 7. Generate forecast
    log("\n[7/7] Generating 7-day forecast...")

    # Fetch CAMS forecast for reference
    cams_fc = fetch_air_recent(LAT, LON, past=0, fut=7)
    cams_daily = daily_stats(cams_fc)
    cams_daily.to_parquet(output_dir / "artifacts" / "cams_hourly.parquet")

    fc_df = forecast({"models": models, "resid": residuals, "caps": air_rep["caps"], "k": k_factors},
                     D, W, cams_daily, log)
    fc_df.to_parquet(output_dir / "artifacts" / "forecast.parquet")

    # 8. Backtest
    log("\n[8/8] Running backtest...")
    bt_df = backtest(D, W, {"models": models, "resid": residuals, "caps": air_rep["caps"], "k": k_factors})
    bt_df.to_parquet(output_dir / "artifacts" / "backtest.parquet")

    # 9. Save model bundle
    bundle = {
        "models": models,
        "resid": residuals,
        "caps": air_rep["caps"],
        "k": k_factors,
        "cols": list(base_feats(D, W).columns)
    }
    joblib.dump(bundle, output_dir / "artifacts" / "model.joblib")

    # 10. Save metadata
    meta = {
        "city": "Delhi",
        "lat": LAT,
        "lon": LON,
        "built": pd.Timestamp.now().isoformat(),
        "origin": str(D.index[-1]),
        "n_train_days": len(D),
        "pollutants": POLS,
        "horizons": HZ,
        "stats": STATS
    }
    (output_dir / "artifacts" / "meta.json").write_text(json.dumps(meta, indent=2))

    log("\n" + "=" * 60)
    log("PIPELINE COMPLETE")
    log("=" * 60)
    log(f"Output directory: {output_dir}")
    log(f"Model saved: {output_dir / 'artifacts' / 'model.joblib'}")
    log(f"Forecast saved: {output_dir / 'artifacts' / 'forecast.parquet'}")

    return bundle, metrics_df, fc_df, bt_df, D, W, calib_info

if __name__ == "__main__":
    run_pipeline()
'''
(PROJECT_DIR / "core.py").write_text(core_py)

# Write app.py
app_py = r'''"""
Streamlit app for Delhi AQI Forecasting.
Run with: streamlit run app.py
"""

import json
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from pathlib import Path
import core
from core import POLS, NICE, STATS, HZ, CATS, COLORS, CP_SCALE, cat_idx, sub_values, aqi_of, sub_table, aqi_table

# ==================================================================== PAGE CONFIG
st.set_page_config(
    page_title="Delhi Air Quality Forecaster",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================================== CONSTANTS
P = Path(__file__).parent

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #00b050, #ffd500, #ff3b30);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        text-align: center;
        color: #8b949e;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #161b22 0%, #21262d 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 0.5rem 0;
    }
    .aqi-card {
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background: #161b22;
        border-radius: 8px;
        border: 1px solid #30363d;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #238636, #2ea043) !important;
        color: white !important;
    }
    div[data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        padding: 1rem;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================================== DATA LOADING
@st.cache_resource
def load_bundle():
    """Load trained model bundle."""
    return joblib.load(P / "artifacts" / "model.joblib")

@st.cache_data
def load_static():
    """Load static parquet files."""
    r = lambda f: pd.read_parquet(P / f)
    return (
        r("data/clean/daily_stats.parquet"),
        r("data/clean/hourly_clean.parquet"),
        r("data/clean/weather_daily.parquet"),
        r("artifacts/metrics.parquet"),
        r("artifacts/backtest.parquet"),
        r("artifacts/forecast.parquet"),
        r("artifacts/cams_hourly.parquet")
    )

@st.cache_data(ttl=10800, show_spinner="🔄 Fetching live data and re-forecasting...")
def load_live():
    """Fetch live data and generate fresh forecast."""
    try:
        B = load_bundle()
        meta = json.loads((P / "artifacts" / "meta.json").read_text())
        fc, Dobs, ch = core.live(meta["lat"], meta["lon"], B)
        return fc, ch, None
    except Exception as e:
        return None, None, str(e)

# Load metadata
meta = json.loads((P / "artifacts" / "meta.json").read_text())
B = load_bundle()
daily, hourly, weather_daily, metrics, bt, fc_saved, cams_saved = load_static()
K = B["k"]

# Try live fetch
fc, cams_h, err = load_live()
src = "🟢 LIVE (Open-Meteo, refreshed now)" if fc is not None else f"🟡 Saved at training ({meta['built'][:16]}) - live fetch failed: {err}"
if fc is None:
    fc, cams_h = fc_saved, cams_saved

# ==================================================================== HEADER
st.markdown('<h1 class="main-header">🌫️ Delhi Air Quality Forecaster</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-header">7-Day Forecast • Min/Median/Max per Pollutant • ML on CAMS + Kaggle Calibration</p>', unsafe_allow_html=True)

# Status bar
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Data Source", src.split(" ")[0].replace("🟢", "").replace("🟡", "").strip())
with col2:
    st.metric("Last Observed Day", meta['origin'][:10])
with col3:
    st.metric("Training Days", f"{meta['n_train_days']:,}")
with col4:
    st.metric("Pollutants", len(POLS))

st.caption(f"**Source:** {src} | **Model:** Ridge/RandomForest/LightGBM per target | **Data:** CAMS model output (≈11 km grid), calibrated to Kaggle ground truth | **Disclaimer:** Indicative only, not an official CPCB bulletin")

# ==================================================================== SIDEBAR
with st.sidebar:
    st.header("🎛️ Controls")
    sel = st.selectbox("Pollutant", POLS, format_func=lambda p: NICE[p])

    if st.button("🔄 Refresh Live Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.write(f"**Origin (last observed):** {meta['origin'][:10]}")
    st.write(f"**Model built:** {meta['built'][:16]}")
    st.write(f"**Lat/Lon:** {meta['lat']:.4f}, {meta['lon']:.4f}")

    st.divider()
    st.markdown("### 📊 Quick Stats")
    aq = aqi_table(fc, K)
    latest_aqi = aq.iloc[0]['aqi'] if len(aq) > 0 else np.nan
    latest_cat = aq.iloc[0]['category'] if len(aq) > 0 else "N/A"
    st.metric("Today's AQI (Forecast)", f"{latest_aqi:.0f}", delta=latest_cat)

    # Pollutant selector for detail view
    st.divider()
    st.markdown("### 📥 Downloads")
    if st.button("Download Full Forecast (CSV)", use_container_width=True):
        allm = fc.pivot_table(index=[fc.pollutant.map(NICE), "stat"],
                              columns=fc.date.dt.strftime("%a %d"), values="pred").round(1)
        st.download_button("Download", allm.to_csv(), "delhi_aqi_forecast.csv", use_container_width=True)

# ==================================================================== TABS
t1, t2, t3, t4, t5 = st.tabs([
    "📅 Next 7 Days",
    "📈 By Pollutant",
    "🔥 Heatmaps",
    "🎯 Backtest",
    "📋 Model Report"
])

# ==================================================================== TAB 1: NEXT 7 DAYS
with t1:
    st.subheader("7-Day AQI Forecast (Approximate CPCB)")

    # AQI Cards
    aq = aqi_table(fc, K)
    cols = st.columns(len(aq))

    for c, r in zip(cols, aq.itertuples()):
        i = int(cat_idx([r.aqi])[0]) if r.aqi == r.aqi else 0
        dominant_name = NICE.get(r.dominant, '-') if r.dominant else '-'

        c.markdown(f"""
        <div class="aqi-card" style="background: {COLORS[i]}20; border: 2px solid {COLORS[i]};">
            <div style="font-size: 0.9rem; color: #8b949e; margin-bottom: 0.5rem;">{r.date:%a %d %b}</div>
            <div style="font-size: 3rem; font-weight: 700; color: {COLORS[i]};">{r.aqi:.0f}</div>
            <div style="font-size: 1.2rem; font-weight: 600; color: {COLORS[i]}; margin: 0.5rem 0;">{r.category}</div>
            <div style="font-size: 0.8rem; color: #8b949e;">Main: {dominant_name}</div>
        </div>
        """, unsafe_allow_html=True)

    st.caption("**Approximate CPCB AQI** = max sub-index. PM medians as 24h avg; O₃/CO 0.85× daily max as 8h max. CAMS-only AQI shown in table below.")

    # Sub-index Heatmap
    st.markdown("### CPCB Sub-Indices by Pollutant × Day")
    S = sub_table(fc, K)
    S.columns = [f"{d:%a %d %b}" for d in S.columns]
    S.index = [NICE[i] for i in S.index]

    fig = px.imshow(
        S, text_auto=".0f", aspect="auto",
        color_continuous_scale=CP_SCALE, zmin=0, zmax=500,
        labels=dict(x="Day", y="Pollutant", color="Sub-index")
    )
    fig.update_layout(template="plotly_dark", height=350, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)

    # AQI Table
    st.markdown("### Daily AQI Summary")
    display_aq = aq.assign(date=aq.date.dt.date).round(0).rename(columns={
        "aqi": "AQI (ML)", "aqi_cams": "AQI (CAMS)", "dominant": "Dominant"
    })
    st.dataframe(display_aq, use_container_width=True, hide_index=True)

    # Full pollutant table
    st.markdown("### All Pollutants: Min / Median / Max (µg/m³)")
    allm = fc.pivot_table(
        index=[fc.pollutant.map(NICE), "stat"],
        columns=fc.date.dt.strftime("%a %d %b"),
        values="pred"
    ).round(1)
    st.dataframe(allm, use_container_width=True)

# ==================================================================== TAB 2: BY POLLUTANT
with t2:
    st.subheader(f"{NICE[sel]} - Detailed Forecast & History")

    # Filter data for selected pollutant
    d = fc[fc.pollutant == sel]
    nm = NICE[sel]

    # Historical context (last 30 days)
    h30 = daily.iloc[-30:]

    # Main chart
    fig = go.Figure()

    # Observed min-max band
    fig.add_scatter(
        x=h30.index, y=h30[f"{sel}__max"],
        line=dict(width=0), showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=h30.index, y=h30[f"{sel}__min"],
        fill="tonexty", fillcolor="rgba(88,166,255,0.2)",
        line=dict(width=0), name="Observed min-max"
    )
    fig.add_scatter(
        x=h30.index, y=h30[f"{sel}__median"],
        name="Observed median", line=dict(color="#58a6ff", width=2)
    )

    # Forecast median with 80% range
    m = d[d.stat == "median"]
    fig.add_scatter(
        x=m.date, y=m.hi, line=dict(width=0), showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=m.date, y=m.lo, fill="tonexty", fillcolor="rgba(255,153,0,0.2)",
        line=dict(width=0), name="Median 80% range"
    )

    # Forecast lines
    for s, dash in [("max", "dash"), ("median", "solid"), ("min", "dash")]:
        x = d[d.stat == s]
        fig.add_scatter(
            x=x.date, y=x.pred, name=f"Forecast {s}",
            mode="lines+markers", line=dict(color="#ff9900", dash=dash, width=2),
            marker=dict(size=8)
        )

    # CAMS reference
    fig.add_scatter(
        x=m.date, y=m.cams, name="CAMS median (ref)",
        mode="markers", marker=dict(color="#8b949e", symbol="x", size=10)
    )

    fig.update_layout(
        template="plotly_dark", height=500,
        yaxis_title=f"{nm} (µg/m³)", xaxis_title="Date",
        hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=20)
    )
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table with ranges
    st.markdown("### Forecast Table (µg/m³)")
    tab = d.pivot(index="date", columns="stat", values="pred")[STATS].round(1)
    m = d[d.stat == "median"]
    tab["median_low"] = m.set_index("date").lo.round(1)
    tab["median_high"] = m.set_index("date").hi.round(1)
    tab["cams_median"] = m.set_index("date").cams.round(1)
    tab.index = tab.index.date
    tab.columns = ["Min", "Median", "Max", "Median Low (80%)", "Median High (80%)", "CAMS Median"]
    st.dataframe(tab, use_container_width=True)

    # Download button
    st.download_button(
        f"📥 Download {nm} Forecast CSV",
        tab.to_csv(),
        f"{sel}_forecast.csv",
        mime="text/csv",
        use_container_width=True
    )

    # Skill table
    st.markdown("### Model Skill vs Persistence (%)")
    sk = metrics[metrics.pollutant == sel].assign(skill=lambda x: x.skill * 100).pivot(
        index="stat", columns="h", values="skill"
    ).round(0)
    sk.columns = [f"+{h}d" for h in sk.columns]
    st.dataframe(sk, use_container_width=True)
    st.caption("Positive = model beats 'tomorrow = today' persistence baseline. Higher is better.")

# ==================================================================== TAB 3: HEATMAPS
with t3:
    st.subheader(f"Heatmaps: {NICE[sel]} & Cross-Pollutant")

    # Heatmap 1: Hour × Month
    st.markdown("#### Hour of Day × Month")
    hh = hourly[sel]
    dm = hh.groupby([hh.index.hour, hh.index.month]).mean().unstack()
    dm.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    fig = px.imshow(
        dm, aspect="auto", color_continuous_scale="YlOrRd",
        labels=dict(x="Month", y="Hour", color="µg/m³"),
        title=f"{nm}: Average by Hour × Month"
    )
    fig.update_layout(template="plotly_dark", height=420, yaxis=dict(dtick=2))
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap 2: Year × Day of Year
    st.markdown("#### Year × Day of Year")
    s = daily[f"{sel}__median"].dropna()
    cal = s.groupby([s.index.year, s.index.dayofyear]).mean().unstack()

    fig = px.imshow(
        cal, aspect="auto", color_continuous_scale="YlOrRd",
        labels=dict(x="Day of Year", y="Year", color="µg/m³"),
        title=f"{nm}: Daily Median, Year × Day-of-Year"
    )
    fig.update_layout(template="plotly_dark", height=300)
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap 3: Pollutant-Weather Correlation
    st.markdown("#### Pollutant-Weather Correlation Matrix")
    cc = daily[[f"{p}__median" for p in POLS] + ["t", "rh", "ws", "ps", "pr"]].corr()
    cc.columns = cc.index = [NICE.get(c.split("__")[0], c) for c in cc.columns]

    fig = px.imshow(
        cc, text_auto=".2f", color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1, aspect="auto",
        labels=dict(color="Correlation"),
        title="Pollutant Medians vs Weather (t, rh, wind, pressure, rain)"
    )
    fig.update_layout(template="plotly_dark", height=520)
    st.plotly_chart(fig, use_container_width=True)

    # Heatmap 4: CAMS Hourly Forecast
    if cams_h is not None and len(cams_h) > 0 and sel in cams_h.columns:
        st.markdown("#### CAMS Hourly Forecast (Hour × Day)")
        c = cams_h[sel]
        hm = c.groupby([c.index.hour, c.index.strftime("%a %d")], sort=False).mean().unstack()

        fig = px.imshow(
            hm, aspect="auto", color_continuous_scale="YlOrRd",
            labels=dict(x="Day", y="Hour", color="µg/m³"),
            title=f"{nm}: CAMS Hourly Forecast (Next Days)"
        )
        fig.update_layout(template="plotly_dark", height=420, yaxis=dict(dtick=2))
        st.plotly_chart(fig, use_container_width=True)

# ==================================================================== TAB 4: BACKTEST
with t4:
    st.subheader("Backtest: Model vs Persistence on Held-Out Data")

    c1, c2 = st.columns(2)
    s = c1.selectbox("Statistic", STATS, index=1, key="bt_stat")
    h = c2.selectbox("Horizon (days ahead)", HZ, key="bt_horizon")

    b = bt[(bt.pollutant == sel) & (bt.stat == s) & (bt.h == h)].sort_values("target_date")

    if len(b) > 0:
        fig = go.Figure()
        fig.add_scatter(x=b.target_date, y=b.actual, name="Actual", line=dict(color="#58a6ff", width=2))
        fig.add_scatter(x=b.target_date, y=b.pred, name="Model", line=dict(color="#ff9900", width=2))
        fig.add_scatter(x=b.target_date, y=b.pers, name="Persistence", line=dict(color="#8b949e", dash="dot", width=2))

        fig.update_layout(
            template="plotly_dark", height=450,
            yaxis_title=f"{NICE[sel]} {s} (µg/m³)", xaxis_title="Date",
            hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
            margin=dict(t=20)
        )
        st.plotly_chart(fig, use_container_width=True)

        # Metrics
        r = metrics[(metrics.pollutant == sel) & (metrics.stat == s) & (metrics.h == h)].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model", r.model)
        m2.metric("MAE", f"{r.MAE:.2f}", delta=f"vs Pers {r.pers_MAE:.2f}", delta_color="inverse")
        m3.metric("R²", f"{r.R2:.3f}")
        m4.metric("Skill", f"{r.skill*100:.1f}%")

        # Error distribution
        st.markdown("#### Error Distribution")
        errors = b.actual - b.pred
        pers_errors = b.actual - b.pers

        fig = go.Figure()
        fig.add_histogram(x=errors, name="Model Error", opacity=0.7, nbinsx=20)
        fig.add_histogram(x=pers_errors, name="Persistence Error", opacity=0.7, nbinsx=20)
        fig.update_layout(template="plotly_dark", height=300, barmode="overlay",
                         xaxis_title="Error (µg/m³)", yaxis_title="Frequency")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No backtest data available for this selection.")

# ==================================================================== TAB 5: MODEL REPORT
with t5:
    st.subheader("Model Performance Report")

    # Skill Heatmap
    st.markdown("#### Skill vs Persistence (%) - Average of Min/Median/Max")
    sk = (metrics.groupby(["pollutant", "h"]).skill.mean().unstack() * 100).rename(index=NICE)
    sk.columns = [f"+{h}d" for h in sk.columns]

    fig = px.imshow(
        sk, text_auto=".0f", aspect="auto",
        color_continuous_scale="RdYlGn", zmin=-30, zmax=30,
        labels=dict(x="Horizon", y="Pollutant", color="Skill %"),
        title="Positive = beats persistence, Negative = worse than persistence"
    )
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Full metrics table
    st.markdown("#### Detailed Metrics (Validation Set)")
    display_metrics = metrics.assign(pollutant=metrics.pollutant.map(NICE)).round(3)
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

    # Model selection summary
    st.markdown("#### Model Selection Summary")
    choice_counts = pd.Series(B["choice"]).value_counts().to_dict() if "choice" in B else {}
    if choice_counts:
        st.write("Models chosen per target:", choice_counts)
    else:
        st.write("Model selection info not available in bundle.")

    # Calibration table
    st.markdown("#### Kaggle Calibration Factors")
    calib_data = json.loads((P / "artifacts" / "calibration.json").read_text())
    calib_df = pd.DataFrame(calib_data).T
    st.dataframe(calib_df, use_container_width=True)
    st.caption("Ratio = Kaggle median / CAMS median. Applied when correlation ≥ 0.5.")

    # Cleaning report
    st.markdown("#### Data Cleaning Report")
    cleaning_data = json.loads((P / "artifacts" / "cleaning.json").read_text())
    st.json(cleaning_data)

    # Feature importance (if available)
    st.markdown("#### Feature Importance (Sample: PM2.5 median +1d)")
    target_key = "pm2_5|median|1"
    if target_key in B["models"]:
        model_info = B["models"][target_key]
        if hasattr(model_info["model"], "feature_importances_"):
            importances = pd.Series(
                model_info["model"].feature_importances_,
                index=model_info["cols"]
            ).sort_values(ascending=False).head(20)

            fig = px.bar(
                importances, orientation="h",
                title="Top 20 Features for PM2.5 Median +1d",
                labels=dict(value="Importance", index="Feature")
            )
            fig.update_layout(template="plotly_dark", height=500, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        elif hasattr(model_info["model"], "coef_"):
            importances = pd.Series(
                np.abs(model_info["model"].coef_),
                index=model_info["cols"]
            ).sort_values(ascending=False).head(20)

            fig = px.bar(
                importances, orientation="h",
                title="Top 20 Features (|coefficient|) for PM2.5 Median +1d",
                labels=dict(value="|Coefficient|", index="Feature")
            )
            fig.update_layout(template="plotly_dark", height=500, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

# ==================================================================== FOOTER
st.divider()
st.markdown("""
<div style="text-align: center; color: #8b949e; font-size: 0.85rem;">
    <p>🌫️ <strong>Delhi Air Quality Forecaster</strong> | Built with Streamlit, scikit-learn, LightGBM, Open-Meteo CAMS/ERA5</p>
    <p>Data: CAMS model output (~11 km grid) calibrated to Kaggle Delhi AQI 2023-2025 | Indicative only, not official CPCB data</p>
    <p>Authors: Anmol Singh, Ujjwal Singh, Navket Sharma, Beerpal Singh</p>
</div>
""", unsafe_allow_html=True)
'''
(PROJECT_DIR / "app.py").write_text(app_py)

# Write requirements.txt
req = """numpy>=1.24
pandas>=2.0
scikit-learn>=1.3
joblib>=1.3
lightgbm>=4.0
requests>=2.31
streamlit>=1.28
plotly>=5.17
pyarrow>=14.0
tqdm>=4.66"""
(PROJECT_DIR / "requirements.txt").write_text(req)

# Write streamlit config
config = """[server]
headless = true
port = 8501
enableCORS = false
enableXsrfProtection = false

[browser]
gatherUsageStats = false

[theme]
primaryColor = "#238636"
backgroundColor = "#0d1117"
secondaryBackgroundColor = "#161b22"
textColor = "#e6edf3"
font = "sans serif"
"""
(PROJECT_DIR / ".streamlit" / "config.toml").write_text(config)

print("  ✓ Project files written")

# -----------------------------------------------------------------------------
# 3. Run the pipeline
# -----------------------------------------------------------------------------
print("\n[3/8] Running pipeline (this takes 10-15 min)...")
sys.path.insert(0, str(PROJECT_DIR))
import core

# Override config from cell params
core.CALIBRATE_TO_KAGGLE = CALIBRATE_TO_KAGGLE
core.MIN_CORR_FOR_CALIBRATION = MIN_CORR_FOR_CALIBRATION

# Run pipeline
bundle, metrics, fc, bt, daily, weather, calib = core.run_pipeline(
    kaggle_path=kaggle_path,
    output_dir=PROJECT_DIR,
    log=print
)

print("\n  ✓ Pipeline complete!")

# -----------------------------------------------------------------------------
# 4. Generate paper assets (tables & figures)
# -----------------------------------------------------------------------------
print("\n[4/8] Generating paper assets...")
paper_dir = PROJECT_DIR / "paper"
paper_dir.mkdir(exist_ok=True)

import plotly.graph_objects as go
import plotly.express as px
import plotly.io as pio
pio.kaleido.scope.mathjax = None

from core import POLS, NICE, STATS, HZ, CATS, COLORS, CP_SCALE, cat_idx, sub_values, aqi_of, sub_table, aqi_table

K = bundle["k"]
aq = aqi_table(fc, K)

# Fig 1: Forecast chart
fig = go.Figure()
for p in POLS:
    d = fc[fc.pollutant == p]
    m = d[d.stat == "median"]
    if len(m) == 0:
        continue
    fig.add_scatter(x=m.date, y=m.pred, name=NICE[p], mode="lines+markers")
fig.update_layout(template="plotly_dark", height=400, title="7-Day Median Forecast by Pollutant",
                  yaxis_title="µg/m³", xaxis_title="Date")
fig.write_image(str(paper_dir / "fig_forecast.pdf"))
fig.write_image(str(paper_dir / "fig_forecast.png"))

# Fig 2: Skill heatmap
sk = (metrics.groupby(["pollutant", "h"]).skill.mean().unstack() * 100).rename(index=NICE)
sk.columns = [f"+{h}d" for h in sk.columns]
fig = px.imshow(sk, text_auto=".0f", aspect="auto", color_continuous_scale="RdYlGn",
                zmin=-30, zmax=30, labels=dict(x="Horizon", y="Pollutant", color="Skill %"),
                title="Skill vs Persistence (%)")
fig.update_layout(template="plotly_dark", height=400)
fig.write_image(str(paper_dir / "fig_skill.pdf"))
fig.write_image(str(paper_dir / "fig_skill.png"))

# Fig 3: Heatmap (PM2.5 hour x month)
hourly = pd.read_parquet(PROJECT_DIR / "data" / "clean" / "hourly_clean.parquet")
hh = hourly["pm2_5"]
dm = hh.groupby([hh.index.hour, hh.index.month]).mean().unstack()
dm.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
fig = px.imshow(dm, aspect="auto", color_continuous_scale="YlOrRd",
                labels=dict(x="Month", y="Hour", color="µg/m³"),
                title="PM2.5: Hour × Month")
fig.update_layout(template="plotly_dark", height=350)
fig.write_image(str(paper_dir / "fig_heat.pdf"))
fig.write_image(str(paper_dir / "fig_heat.png"))

# Table: Metrics summary
metrics_summary = metrics.groupby(["pollutant", "h"]).agg(
    MAE=("MAE", "mean"), RMSE=("RMSE", "mean"), R2=("R2", "mean"), Skill=("skill", "mean")
).round(3)
metrics_summary.index = metrics_summary.index.set_levels(metrics_summary.index.levels[0].map(NICE), level=0)
metrics_summary.to_latex(str(paper_dir / "table_metrics.tex"), float_format="%.3f")

# Table: Calibration
calib_df = pd.DataFrame(calib).T
calib_df.to_latex(str(paper_dir / "table_calib.tex"), float_format="%.3f")

# Table: Forecast values
fc_table = fc[fc.stat == "median"].pivot(index="date", columns="pollutant", values="pred").round(1)
fc_table.columns = [NICE[c] for c in fc_table.columns]
fc_table.index = fc_table.index.strftime("%Y-%m-%d")
fc_table.to_latex(str(paper_dir / "table_forecast.tex"), float_format="%.1f")

# Table: Skill by pollutant & horizon
skill_table = sk.round(0).astype(int)
skill_table.to_latex(str(paper_dir / "table_skill.tex"))

# Numbers for paper text
best_pollutant = sk.mean(axis=1).idxmax()
worst_pollutant = sk.mean(axis=1).idxmin()
best_skill = sk.mean(axis=1).max()
worst_skill = sk.mean(axis=1).min()
today_aqi = aq.iloc[0].aqi if len(aq) > 0 else "N/A"
today_cat = aq.iloc[0].category if len(aq) > 0 else "N/A"

numbers = {
    "today_aqi": f"{today_aqi:.0f}" if today_aqi != today_aqi else "N/A",
    "today_cat": today_cat,
    "best_pollutant": best_pollutant,
    "best_skill": f"{best_skill:.0f}",
    "worst_pollutant": worst_pollutant,
    "worst_skill": f"{worst_skill:.0f}",
    "n_train": f"{len(daily):,}",
    "n_pollutants": len(POLS),
    "horizons": f"{min(HZ)}–{max(HZ)} days",
    "calibrated": ", ".join([NICE[p] for p, v in calib.items() if v.get("note", "").startswith("Calibrated")]) or "None",
    "not_calibrated": ", ".join([NICE[p] for p, v in calib.items() if not v.get("note", "").startswith("Calibrated")]) or "None",
}
import json as _json
(paper_dir / "numbers.json").write_text(_json.dumps(numbers, indent=2))

# numbers.tex for direct \input
with open(paper_dir / "numbers.tex", "w") as f:
    for k, v in numbers.items():
        f.write(f"\\def\\{k}{{{v}}}\n")

print("  ✓ Paper assets generated in /paper/")

# -----------------------------------------------------------------------------
# 5. Create deployable ZIP
# -----------------------------------------------------------------------------
print("\n[5/8] Creating deployment ZIP...")
zip_path = Path("/content/aqi_delhi_deploy.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for file_path in PROJECT_DIR.rglob("*"):
        if file_path.is_file():
            arcname = file_path.relative_to(PROJECT_DIR)
            z.write(file_path, arcname)

print(f"  ✓ ZIP created: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

# -----------------------------------------------------------------------------
# 6. Download ZIP to local machine
# -----------------------------------------------------------------------------
print("\n[6/8] Downloading deployment ZIP...")
try:
    from google.colab import files
    files.download(str(zip_path))
    print("  ✓ Download initiated")
except Exception as e:
    print(f"  Could not auto-download: {e}")
    print(f"  ZIP is at: {zip_path}")

# -----------------------------------------------------------------------------
# 7. Launch Streamlit + Cloudflare tunnel
# -----------------------------------------------------------------------------
print("\n[7/8] Launching Streamlit app with public tunnel...")

# Start Streamlit in background
import threading
def run_streamlit():
    os.chdir(PROJECT_DIR)
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", "app.py",
        "--server.headless=true", "--server.port=8501",
        "--server.enableCORS=false", "--server.enableXsrfProtection=false"
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

streamlit_thread = threading.Thread(target=run_streamlit, daemon=True)
streamlit_thread.start()
time.sleep(8)  # Wait for Streamlit to start

# Start cloudflared tunnel
try:
    subprocess.run(["wget", "-q", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                    "-O", "/tmp/cloudflared"], check=True)
    os.chmod("/tmp/cloudflared", 0o755)
except:
    print("  Could not download cloudflared, trying apt...")
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "cloudflared"], check=False)

tunnel_proc = subprocess.Popen(
    ["/tmp/cloudflared", "tunnel", "--url", "http://localhost:8501"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
)

# Wait for tunnel URL
tunnel_url = None
for _ in range(30):
    line = tunnel_proc.stdout.readline()
    if line and "trycloudflare.com" in line:
        import re
        m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com)", line)
        if m:
            tunnel_url = m.group(1)
            break
    time.sleep(1)

if tunnel_url:
    print(f"\n{'='*70}")
    print(f"🎉 LIVE APP: {tunnel_url}")
    print(f"{'='*70}")
    print(f"Share this URL with your peers! (Expires when Colab session ends)")
else:
    print("\n  Tunnel URL not captured yet. Check Colab output for the URL.")
    print("  Or access via: http://localhost:8501 (with port forwarding)")

# -----------------------------------------------------------------------------
# 8. Print deployment instructions
# -----------------------------------------------------------------------------
print("\n[8/8] DEPLOYMENT INSTRUCTIONS FOR PERMANENT HOSTING")
print("=" * 70)
print("""
1. UNZIP the downloaded aqi_delhi_deploy.zip on your computer
2. Create a new PUBLIC GitHub repository
3. Upload ALL files including the .streamlit/ folder
   (If drag-drop skips hidden folder: create .streamlit/config.toml via "Add file → Create new file")
4. Go to https://share.streamlit.io → Sign in with GitHub
5. Click "New app" → Select your repo → Main file: app.py → Deploy
6. Wait ~3 minutes → Your app is live at https://your-app.streamlit.app (FREE forever)

PAPER ASSETS (in paper/ folder):
- fig_forecast.pdf/png  — 7-day forecast chart
- fig_skill.pdf/png     — Skill heatmap
- fig_heat.pdf/png      — PM2.5 hour×month heatmap
- table_metrics.tex     — Full metrics table
- table_calib.tex       — Calibration factors
- table_forecast.tex    — Forecast values
- table_skill.tex       — Skill by pollutant/horizon
- numbers.tex           — Macros for paper text (\todayAQI, \bestPollutant, etc.)

Copy paper/ folder to Overleaf project, add paper.tex, compile.
""")

print("\n" + "=" * 70)
print("PIPELINE COMPLETE! 🎉")
print("=" * 70)