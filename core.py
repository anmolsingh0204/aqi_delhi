"""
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