"""
Fast AQI Forecasting Model - Optimized for speed.
Trains on Kaggle 2023-2025 hourly data. Uses LightGBM only, fewer horizons, efficient features.
"""

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==================================================================== CONFIG
POLLUTANTS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone", "dust"]
TARGETS = POLLUTANTS + ["us_aqi", "european_aqi"]
# Key horizons: 1h, 3h, 6h, 12h, 24h, 48h, 168h (1 week)
HORIZONS = [1, 3, 6, 12, 24, 48, 168]
TEST_START = "2025-01-01"
ARTIFACTS_DIR = Path("artifacts_fast")

# ==================================================================== DATA LOADING
def load_kaggle_data():
    """Load and preprocess Kaggle hourly data."""
    cache_path = Path.home() / ".cache" / "kagglehub" / "datasets" / "sumanbera19" / "delhi-air-quality-dataset-20232025-aqi-data" / "versions" / "1"
    csv_files = list(cache_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("Kaggle dataset not found. Run kagglehub download first.")

    df = pd.read_csv(csv_files[0])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    keep_cols = TARGETS + ["hour", "day_of_week", "month"]
    df = df[keep_cols].copy()

    print(f"Loaded {len(df)} hourly records from {df.index.min()} to {df.index.max()}")
    return df

# ==================================================================== FAST FEATURE ENGINEERING
def create_features_fast(df):
    """Create features efficiently using vectorized operations."""
    # Convert day_of_week from string to int
    dow_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
               "Friday": 4, "Saturday": 5, "Sunday": 6}
    df = df.copy()
    df["dow"] = df["day_of_week"].map(dow_map).astype(int)
    df["hour"] = df["hour"].astype(int)
    df["month"] = df["month"].astype(int)

    # Build all features at once using concat (avoids fragmentation)
    feature_dfs = []

    # Lag features - only key lags
    key_lags = [1, 2, 3, 6, 12, 24, 48, 72, 168]
    for target in TARGETS:
        lags = pd.DataFrame({f"{target}_lag{lag}": df[target].shift(lag) for lag in key_lags}, index=df.index)
        feature_dfs.append(lags)

    # Rolling stats - only key windows
    key_windows = [6, 12, 24, 48, 168]
    for target in TARGETS:
        roll = pd.DataFrame({
            f"{target}_roll_mean_{w}": df[target].rolling(w, min_periods=1).mean().shift(1)
            for w in key_windows
        }, index=df.index)
        roll = pd.concat([roll, pd.DataFrame({
            f"{target}_roll_std_{w}": df[target].rolling(w, min_periods=2).std().shift(1)
            for w in key_windows
        }, index=df.index)], axis=1)
        feature_dfs.append(roll)

    # Temporal features
    temporal = pd.DataFrame(index=df.index)
    temporal["hour"] = df["hour"]
    temporal["dow"] = df["dow"]
    temporal["month"] = df["month"]
    temporal["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    temporal["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    temporal["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    temporal["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    temporal["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    temporal["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    temporal["is_winter"] = ((df["month"] == 12) | (df["month"] == 1) | (df["month"] == 2)).astype(int)
    temporal["is_summer"] = ((df["month"] >= 4) & (df["month"] <= 6)).astype(int)
    temporal["is_monsoon"] = ((df["month"] >= 7) & (df["month"] <= 9)).astype(int)
    temporal["is_stubble"] = ((df["month"] == 10) | (df["month"] == 11)).astype(int)
    feature_dfs.append(temporal)

    # Concat all features at once
    F = pd.concat(feature_dfs, axis=1)
    F = F.dropna()
    print(f"  Features: {F.shape[1]} columns, {len(F)} samples")
    return F

def create_targets_fast(df, horizons):
    """Create target variables for each horizon."""
    targets = {}
    for h in horizons:
        for target in TARGETS:
            targets[f"{target}_h{h}"] = df[target].shift(-h)
    return pd.DataFrame(targets, index=df.index)

# ==================================================================== FAST TRAINING
def train_target_fast(X, y, target_name):
    """Train a single LightGBM model (no CV model selection for speed)."""
    # Split: 80% train, 20% validation (time-based)
    n = len(X)
    split = int(n * 0.8)
    X_train, X_val = X.iloc[:split], X.iloc[split:]
    y_train, y_val = y.iloc[:split], y.iloc[split:]

    # Remove NaN
    train_mask = y_train.notna()
    val_mask = y_val.notna()
    X_train, y_train = X_train[train_mask], y_train[train_mask]
    X_val, y_val = X_val[val_mask], y_val[val_mask]

    if len(X_train) < 500 or len(X_val) < 50:
        return None

    # Train LightGBM
    model = LGBMRegressor(
        n_estimators=200, learning_rate=0.05,
        num_leaves=31, min_child_samples=20,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, n_jobs=-1, verbosity=-1
    )
    model.fit(X_train, y_train)

    # Validate
    val_pred = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_pred)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    val_r2 = r2_score(y_val, val_pred)

    # Persistence baseline
    pers_pred = np.full_like(y_val, y_train.iloc[-1])
    pers_mae = mean_absolute_error(y_val, pers_pred)
    skill = 1 - (val_mae / pers_mae) if pers_mae > 0 else 0

    # Residual quantiles for prediction intervals
    pred_train = model.predict(X_train)
    resid = y_train - pred_train
    q10, q90 = np.percentile(resid, [10, 90])

    return {
        "model": model,
        "model_name": "LightGBM",
        "val_mae": val_mae,
        "val_rmse": val_rmse,
        "val_r2": val_r2,
        "pers_mae": pers_mae,
        "skill": skill,
        "q10": float(q10),
        "q90": float(q90),
        "n_train": len(X_train)
    }

def train_all_fast():
    """Train models for all targets and horizons."""
    print("=" * 60)
    print("FAST AQI FORECASTING - TRAINING")
    print("=" * 60)

    # Load data
    df = load_kaggle_data()

    # Create features
    print("\n[1/4] Creating features...")
    F = create_features_fast(df)

    # Create targets
    print("\n[2/4] Creating targets for horizons:", HORIZONS)
    targets_df = create_targets_fast(df, HORIZONS)

    # Align
    common_idx = F.index.intersection(targets_df.dropna(how='all').index)
    F = F.loc[common_idx]
    targets_df = targets_df.loc[common_idx]
    print(f"  Aligned: {len(F)} samples")

    # Split
    train_mask = F.index < TEST_START
    test_mask = F.index >= TEST_START
    print(f"  Train: {train_mask.sum()} (2023-2024), Test: {test_mask.sum()} (2025)")

    # Train models
    print("\n[3/4] Training models...")
    all_models = {}
    all_metrics = []

    for target_name in targets_df.columns:
        y = targets_df[target_name]
        if y.notna().sum() < 500:
            continue

        result = train_target_fast(F, y, target_name)
        if result is None:
            continue

        all_models[target_name] = {
            "model": result["model"],
            "model_name": result["model_name"],
            "features": F.columns.tolist(),
            "q10": result["q10"],
            "q90": result["q90"]
        }

        all_metrics.append({
            "target": target_name,
            "model": result["model_name"],
            "MAE": result["val_mae"],
            "RMSE": result["val_rmse"],
            "R2": result["val_r2"],
            "pers_MAE": result["pers_mae"],
            "skill": result["skill"],
            "n_train": result["n_train"]
        })

        print(f"  {target_name:25s} | MAE={result['val_mae']:6.1f} | R2={result['val_r2']:.3f} | Skill={result['skill']*100:5.1f}%")

    metrics_df = pd.DataFrame(all_metrics)

    # Test set evaluation
    print("\n[4/4] Evaluating on test set (2025)...")
    test_results = evaluate_test_fast(all_models, F, targets_df, test_mask)

    # Save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "models": all_models,
        "features": F.columns.tolist(),
        "targets": TARGETS,
        "horizons": HORIZONS,
        "test_start": TEST_START
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model.joblib")
    metrics_df.to_parquet(ARTIFACTS_DIR / "metrics.parquet")
    test_results.to_parquet(ARTIFACTS_DIR / "test_results.parquet")

    meta = {
        "city": "Delhi",
        "built": pd.Timestamp.now().isoformat(),
        "train_period": "2023-2024",
        "test_period": "2025",
        "pollutants": TARGETS,
        "horizons": HORIZONS,
        "n_train_samples": int(train_mask.sum()),
        "n_test_samples": int(test_mask.sum())
    }
    (ARTIFACTS_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Models: {ARTIFACTS_DIR / 'model.joblib'}")
    print(f"Metrics: {ARTIFACTS_DIR / 'metrics.parquet'}")
    print(f"Test results: {ARTIFACTS_DIR / 'test_results.parquet'}")

    return bundle, metrics_df, test_results

def evaluate_test_fast(models, F, targets_df, test_mask):
    """Evaluate on 2025 test set."""
    results = []

    for target_name, model_info in models.items():
        model = model_info["model"]
        feats = model_info["features"]
        q10, q90 = model_info["q10"], model_info["q90"]

        X_test = F.loc[test_mask, feats]
        y_test = targets_df.loc[test_mask, target_name]

        mask = y_test.notna() & X_test.notna().all(axis=1)
        X_test = X_test[mask]
        y_test = y_test[mask]

        if len(X_test) == 0:
            continue

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        pers_pred = np.full_like(y_test, y_test.shift(1).fillna(y_test.mean()))
        pers_mae = mean_absolute_error(y_test, pers_pred)
        skill = 1 - (mae / pers_mae) if pers_mae > 0 else 0

        lo = y_pred + q10
        hi = y_pred + q90
        coverage = ((y_test >= lo) & (y_test <= hi)).mean()

        results.append({
            "target": target_name,
            "model": model_info["model_name"],
            "test_MAE": mae,
            "test_RMSE": rmse,
            "test_R2": r2,
            "test_pers_MAE": pers_mae,
            "test_skill": skill,
            "test_coverage_80": coverage,
            "n_test": len(y_test)
        })

        print(f"  {target_name:25s} | MAE={mae:6.1f} | R2={r2:.3f} | Skill={skill*100:5.1f}% | Coverage={coverage*100:4.1f}%")

    return pd.DataFrame(results)

# ==================================================================== FORECASTING
def forecast_next(bundle, df, n_hours=168):
    """Generate forecast for next n_hours."""
    F = create_features_fast(df)
    latest = F.iloc[[-1]]

    forecasts = {}
    for target_name, model_info in bundle["models"].items():
        model = model_info["model"]
        feats = model_info["features"]
        q10, q90 = model_info["q10"], model_info["q90"]

        X = latest[feats].copy()
        for col in feats:
            if col not in X.columns:
                X[col] = 0
        X = X[feats]

        pred = float(model.predict(X)[0])
        forecasts[target_name] = {
            "prediction": pred,
            "lower_80": pred + q10,
            "upper_80": pred + q90,
            "model": model_info["model_name"]
        }

    return forecasts

if __name__ == "__main__":
    train_all_fast()