"""
Enhanced Streamlit App for Delhi AQI Forecasting - LightGBM Model.
Run with: streamlit run app_simple.py
"""

import json
import numpy as np
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from pathlib import Path
from datetime import datetime, timedelta

# ==================================================================== CONFIG
ARTIFACTS_DIR = Path(".")
POLLUTANTS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
              "sulphur_dioxide", "ozone", "dust"]
TARGETS = POLLUTANTS + ["us_aqi", "european_aqi"]
NICE = {"pm2_5": "PM2.5", "pm10": "PM10", "carbon_monoxide": "CO",
        "nitrogen_dioxide": "NO2", "sulphur_dioxide": "SO2",
        "ozone": "O3", "dust": "Dust", "us_aqi": "US AQI", "european_aqi": "EU AQI"}
UNITS = {p: "µg/m³" for p in POLLUTANTS}
UNITS.update({"us_aqi": "AQI", "european_aqi": "AQI"})

HORIZONS = [1, 3, 6, 12, 24, 48, 168]
HORIZON_LABELS = {1: "1h", 3: "3h", 6: "6h", 12: "12h", 24: "24h", 48: "48h", 168: "168h"}

# CPCB AQI breakpoints (µg/m³ except CO in mg/m³)
BP = {
    "pm2_5": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "nitrogen_dioxide": [0, 40, 80, 180, 280, 400, 520],
    "sulphur_dioxide": [0, 40, 80, 380, 800, 1600, 2000],
    "ozone": [0, 50, 100, 168, 208, 748, 1000],
    "carbon_monoxide": [0, 1, 2, 10, 17, 34, 50],  # mg/m³
}
AQI_PTS = [0, 50, 100, 200, 300, 400, 500]
CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
COLORS = ["#00b050", "#92d050", "#ffd500", "#ff9900", "#ff3b30", "#9c0a0a"]

def subindex(p, v):
    """Calculate CPCB sub-index for a pollutant value."""
    return float(np.interp(v, BP[p], AQI_PTS))

def cat_idx(a):
    """Convert AQI values to category indices."""
    return np.digitize(np.asarray(a, dtype=float), [50, 100, 200, 300, 400], right=True)

def compute_aqi(pred_dict):
    """Compute approximate CPCB AQI from pollutant predictions."""
    subs = {}
    for p in ["pm2_5", "pm10", "nitrogen_dioxide", "sulphur_dioxide"]:
        if p in pred_dict:
            subs[p] = subindex(p, pred_dict[p])
    if "ozone" in pred_dict:
        subs["ozone"] = subindex("ozone", 0.85 * pred_dict["ozone"])
    if "carbon_monoxide" in pred_dict:
        # Convert µg/m³ to mg/m³ for CO
        subs["carbon_monoxide"] = subindex("carbon_monoxide", 0.85 * pred_dict["carbon_monoxide"] / 1000.0)
    return max(subs.values()) if subs else np.nan, subs

def get_forecast_datetime(base_time, hours_ahead):
    """Get the actual datetime for a forecast horizon."""
    return base_time + timedelta(hours=hours_ahead)

# ==================================================================== LOAD MODEL & DATA
@st.cache_resource
def load_model():
    """Load trained model bundle from root."""
    model_path = Path("model.joblib")
    return joblib.load(model_path)

@st.cache_data
def load_kaggle_data():
    """Load Kaggle data from local CSV (works on Streamlit Cloud)."""
    local_csv = Path("data/kaggle_aqi.csv")
    if not local_csv.exists():
        return None
    df = pd.read_csv(local_csv)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df[TARGETS + ["hour", "day_of_week", "month"]].copy()

@st.cache_data
def create_features_fast(df):
    """Create features (same as training)."""
    dow_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3,
               "Friday": 4, "Saturday": 5, "Sunday": 6}
    df = df.copy()
    df["dow"] = df["day_of_week"].map(dow_map).astype(int)
    df["hour"] = df["hour"].astype(int)
    df["month"] = df["month"].astype(int)

    feature_dfs = []
    key_lags = [1, 2, 3, 6, 12, 24, 48, 72, 168]
    key_windows = [6, 12, 24, 48, 168]

    for target in TARGETS:
        lags = pd.DataFrame({f"{target}_lag{lag}": df[target].shift(lag) for lag in key_lags}, index=df.index)
        feature_dfs.append(lags)

        roll = pd.DataFrame({
            f"{target}_roll_mean_{w}": df[target].rolling(w, min_periods=1).mean().shift(1)
            for w in key_windows
        }, index=df.index)
        roll = pd.concat([roll, pd.DataFrame({
            f"{target}_roll_std_{w}": df[target].rolling(w, min_periods=2).std().shift(1)
            for w in key_windows
        }, index=df.index)], axis=1)
        feature_dfs.append(roll)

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

    F = pd.concat(feature_dfs, axis=1)
    return F.dropna()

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

# ==================================================================== LOAD
bundle = load_model()
df = load_kaggle_data()
meta = json.loads((Path("meta.json")).read_text())

# Generate forecast
forecast = forecast_next(bundle, df)

# Get the base time (last data point in training data)
base_time = df.index[-1]
# Current actual time
now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)

# ==================================================================== UI
st.set_page_config(
    page_title="Delhi AQI Forecaster",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 2.5rem; font-weight: 700;
        background: linear-gradient(90deg, #00b050, #ffd500, #ff3b30);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.5rem;}
    .sub-header {text-align: center; color: #8b949e; margin-bottom: 2rem;}
    .aqi-card {border-radius: 16px; padding: 1.5rem; text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);}
    .stTabs [data-baseweb="tab"] {height: 50px; padding: 0 24px;
        background: #161b22; border-radius: 8px; border: 1px solid #30363d;}
    .stTabs [aria-selected="true"] {background: linear-gradient(90deg, #238636, #2ea043) !important; color: white !important;}
    div[data-testid="metric-container"] {background: #161b22; border: 1px solid #30363d; padding: 1rem; border-radius: 8px;}
    .time-badge {display: inline-block; padding: 0.25rem 0.75rem; border-radius: 20px;
        background: #238636; color: white; font-size: 0.85rem; font-weight: 500; margin: 0.25rem;}
    .forecast-time {font-size: 0.9rem; color: #8b949e; margin-top: 0.25rem;}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<h1 class="main-header">🌫️ Delhi Air Quality Forecaster</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">LightGBM Model • Trained on Kaggle Delhi AQI 2023-2025 • Hourly Forecasts</p>', unsafe_allow_html=True)

# Time reference bar
st.markdown(f"""
<div style="display: flex; gap: 1rem; justify-content: center; flex-wrap: wrap; margin-bottom: 1rem;">
    <span class="time-badge">📅 Forecast Base: {base_time.strftime('%a, %d %b %Y %H:%M IST')}</span>
    <span class="time-badge">🕐 Current Time: {now.strftime('%a, %d %b %Y %H:%M IST')}</span>
    <span class="time-badge">🤖 Model Built: {meta['built'][:16]}</span>
</div>
""", unsafe_allow_html=True)

# Status bar
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Model", "LightGBM")
with col2:
    st.metric("Train Period", "2023-2024")
with col3:
    st.metric("Test Period", "2025")
with col4:
    st.metric("Pollutants", len(POLLUTANTS))

st.caption(f"**Train samples:** {meta['n_train_samples']:,} | **Test samples:** {meta['n_test_samples']:,} | **Disclaimer:** Indicative only, not official CPCB data")

# Sidebar - Cleaned up
with st.sidebar:
    st.header("🎛️ Controls")

    # Pollutant selector
    all_targets = TARGETS
    sel = st.selectbox("Select Pollutant/Target", all_targets, format_func=lambda p: f"{NICE[p]} ({UNITS[p]})")

    st.divider()

    st.markdown("**Available Horizons:**")
    horizon_cols = st.columns(2)
    for i, h in enumerate(HORIZONS):
        with horizon_cols[i % 2]:
            st.caption(f"• {HORIZON_LABELS[h]} ({h}h)")

    st.divider()
    st.markdown("### 📥 Download Forecast")
    if st.button("Download Full Forecast (CSV)", use_container_width=True):
        fc_data = []
        for target_name, pred in forecast.items():
            fc_data.append({
                "target": target_name,
                "name": NICE.get(target_name.split("_h")[0], target_name),
                "horizon_h": int(target_name.split("_h")[1]) if "_h" in target_name else 0,
                "unit": UNITS.get(target_name.split("_h")[0], ""),
                "prediction": pred["prediction"],
                "lower_80": pred["lower_80"],
                "upper_80": pred["upper_80"],
                "model": pred["model"]
            })
        fc_df = pd.DataFrame(fc_data)
        st.download_button("Download CSV", fc_df.to_csv(index=False), "delhi_aqi_forecast.csv", use_container_width=True)

# ==================================================================== TABS
t1, t2, t3, t4 = st.tabs([
    "📊 Current Forecast",
    "📈 By Pollutant",
    "🔥 Model Performance",
    "📋 About"
])

# ==================================================================== TAB 1: CURRENT FORECAST
with t1:
    st.subheader("Current Forecast Overview")

    # AQI card - use 1-hour horizon predictions (next hour)
    next_hour_preds = {k.replace("_h1", ""): v["prediction"] for k, v in forecast.items() if k.endswith("_h1")}
    aqi_val, subs = compute_aqi(next_hour_preds)

    # Next hour datetime
    next_hour_dt = get_forecast_datetime(base_time, 1)

    if not np.isnan(aqi_val):
        cat_i = int(cat_idx([aqi_val])[0])
        dominant = max(subs, key=subs.get) if subs else "-"
        st.markdown(f"""
        <div class="aqi-card" style="background: {COLORS[cat_i]}20; border: 3px solid {COLORS[cat_i]};">
            <div style="font-size: 1rem; color: #8b949e; margin-bottom: 0.5rem;">
                Approximate CPCB AQI — Next Hour
                <br><span class="forecast-time">Valid for: {next_hour_dt.strftime('%a, %d %b %Y %H:%M IST')}</span>
            </div>
            <div style="font-size: 4rem; font-weight: 700; color: {COLORS[cat_i]};">{aqi_val:.0f}</div>
            <div style="font-size: 1.5rem; font-weight: 600; color: {COLORS[cat_i]}; margin: 0.5rem 0;">{CATS[cat_i]}</div>
            <div style="font-size: 0.9rem; color: #8b949e;">Dominant Pollutant: {NICE.get(dominant, dominant)}</div>
        </div>
        """, unsafe_allow_html=True)

    # Sub-index table with colors
    st.markdown("### CPCB Sub-Indices (Next Hour)")
    st.caption(f"Forecast time: {next_hour_dt.strftime('%a, %d %b %Y %H:%M IST')}")
    sub_df = pd.DataFrame([{"Pollutant": NICE[p], "Sub-index": int(v), "Category": CATS[int(cat_idx([v])[0])]} for p, v in subs.items()])
    sub_df = sub_df.sort_values("Sub-index", ascending=False)

    # Color the sub-index column
    def color_subindex(val):
        idx = int(cat_idx([val])[0])
        return f'background-color: {COLORS[idx]}40; color: {COLORS[idx]}; font-weight: bold'

    st.dataframe(
        sub_df.style.map(color_subindex, subset=["Sub-index"]).format({"Sub-index": "{:.0f}"}),
        use_container_width=True, hide_index=True
    )

    # All targets - Next Hour Forecast table with datetime
    st.markdown("### All Targets — Next Hour Forecast")
    st.caption(f"Forecast time: {next_hour_dt.strftime('%a, %d %b %Y %H:%M IST')}")
    fc_data = []
    for target_name, pred in forecast.items():
        if target_name.endswith("_h1"):  # Only 1-hour horizon
            base_name = target_name[:-3]
            fc_data.append({
                "Pollutant": NICE.get(base_name, base_name),
                "Prediction": f"{pred['prediction']:.1f}",
                "80% CI": f"[{pred['lower_80']:.1f}, {pred['upper_80']:.1f}]",
                "Unit": UNITS.get(base_name, "")
            })
    fc_df = pd.DataFrame(fc_data)
    st.dataframe(fc_df, use_container_width=True, hide_index=True)

    # Today's Forecast (Next 24h) - Multi-horizon for all pollutants with actual dates
    st.markdown("### Today's Forecast (Next 24 Hours)")

    today_horizons = [1, 3, 6, 12, 24]
    today_data = []
    for h in today_horizons:
        forecast_dt = get_forecast_datetime(base_time, h)
        row = {
            "Horizon": HORIZON_LABELS[h],
            "Forecast Time": forecast_dt.strftime('%a %d %b, %H:%M'),
        }
        for p in POLLUTANTS:
            key = f"{p}_h{h}"
            if key in forecast:
                row[NICE[p]] = f"{forecast[key]['prediction']:.1f}"
            else:
                row[NICE[p]] = "—"
        today_data.append(row)
    today_df = pd.DataFrame(today_data)
    st.dataframe(today_df, use_container_width=True, hide_index=True)

    st.caption("Values in µg/m³ | Model predicts at discrete horizons (not continuous hourly)")

    # 7-Day Outlook Summary
    st.markdown("### 7-Day Outlook Summary")
    st.caption("Daily snapshots at 24h, 48h, 168h horizons")

    daily_horizons = [24, 48, 168]
    daily_data = []
    for h in daily_horizons:
        forecast_dt = get_forecast_datetime(base_time, h)
        # Calculate AQI for this horizon
        h_preds = {k.replace(f"_h{h}", ""): v["prediction"] for k, v in forecast.items() if k.endswith(f"_h{h}")}
        h_aqi, h_subs = compute_aqi(h_preds)

        daily_data.append({
            "Day": f"Day {h//24}" if h < 168 else "Day 7",
            "Date": forecast_dt.strftime('%a, %d %b %Y'),
            "Time": forecast_dt.strftime('%H:%M'),
            "AQI": f"{h_aqi:.0f}" if not np.isnan(h_aqi) else "—",
            "Category": CATS[int(cat_idx([h_aqi])[0])] if not np.isnan(h_aqi) else "—",
            "Dominant": max(h_subs, key=h_subs.get) if h_subs else "—",
        })
    daily_df = pd.DataFrame(daily_data)
    daily_df["Dominant"] = daily_df["Dominant"].map(lambda x: NICE.get(x, x) if x != "—" else "—")
    st.dataframe(daily_df, use_container_width=True, hide_index=True)

# ==================================================================== TAB 2: BY POLLUTANT
with t2:
    st.subheader(f"{NICE[sel]} - Multi-Horizon Forecast")

    # Get predictions for all horizons for selected pollutant
    horizons_data = []
    for h in HORIZONS:
        key = f"{sel}_h{h}"
        if key in forecast:
            p = forecast[key]
            forecast_dt = get_forecast_datetime(base_time, h)
            horizons_data.append({
                "Horizon": HORIZON_LABELS[h],
                "Hours Ahead": h,
                "Forecast Time": forecast_dt,
                "Prediction": p["prediction"],
                "Lower 80%": p["lower_80"],
                "Upper 80%": p["upper_80"]
            })

    if horizons_data:
        hdf = pd.DataFrame(horizons_data)

        # Plot with actual datetime on x-axis
        fig = go.Figure()
        fig.add_scatter(
            x=hdf["Forecast Time"], y=hdf["Upper 80%"],
            line=dict(width=0), showlegend=False, hoverinfo="skip"
        )
        fig.add_scatter(
            x=hdf["Forecast Time"], y=hdf["Lower 80%"],
            fill="tonexty", fillcolor="rgba(255,153,0,0.2)",
            line=dict(width=0), name="80% Confidence Interval"
        )
        fig.add_scatter(
            x=hdf["Forecast Time"], y=hdf["Prediction"],
            name="Forecast", mode="lines+markers",
            line=dict(color="#ff9900", width=3),
            marker=dict(size=10)
        )
        fig.update_layout(
            template="plotly_dark", height=450,
            yaxis_title=f"{NICE[sel]} ({UNITS[sel]})", xaxis_title="Date & Time",
            hovermode="x unified",
            xaxis=dict(tickformat="%a %d %b\n%H:%M")
        )
        st.plotly_chart(fig, use_container_width=True)

        # Interactive table with actual forecast times
        st.markdown("### Forecast Details")
        display_df = hdf.copy()
        display_df["Forecast Time"] = display_df["Forecast Time"].dt.strftime('%a, %d %b %Y %H:%M IST')
        display_df["Prediction"] = display_df["Prediction"].round(1)
        display_df["Lower 80%"] = display_df["Lower 80%"].round(1)
        display_df["Upper 80%"] = display_df["Upper 80%"].round(1)
        display_df = display_df[["Horizon", "Forecast Time", "Prediction", "Lower 80%", "Upper 80%"]]
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        # Quick stats
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Next Hour (1h)", f"{hdf[hdf['Hours Ahead']==1]['Prediction'].values[0]:.1f} {UNITS[sel]}")
        with c2:
            st.metric("Tomorrow (24h)", f"{hdf[hdf['Hours Ahead']==24]['Prediction'].values[0]:.1f} {UNITS[sel]}")
        with c3:
            st.metric("In 7 Days (168h)", f"{hdf[hdf['Hours Ahead']==168]['Prediction'].values[0]:.1f} {UNITS[sel]}")

    # ==================================================================== HISTORICAL LOOKUP (in Tab 2)
    st.divider()
    st.subheader("📅 Historical Lookup — Actual Past AQI")
    st.caption("Select any date from the training data (2023-2025) to see actual recorded values")

    # Date picker for historical data
    hist_min = df.index.min().date()
    hist_max = df.index.max().date()
    selected_date = st.date_input(
        "Pick a date",
        value=hist_max,
        min_value=hist_min,
        max_value=hist_max,
        key="hist_date_picker"
    )

    if selected_date:
        selected_ts = pd.Timestamp(selected_date)
        # Get data for that day
        day_data = df[df.index.date == selected_date]

        if len(day_data) > 0:
            st.markdown(f"### Actual Data for {selected_date.strftime('%a, %d %b %Y')}")

            # Hourly chart for selected pollutant
            if sel in day_data.columns:
                fig_hist = go.Figure()
                fig_hist.add_scatter(
                    x=day_data.index, y=day_data[sel],
                    mode="lines+markers", name=NICE[sel],
                    line=dict(color="#58a6ff", width=2), marker=dict(size=6)
                )
                fig_hist.update_layout(
                    template="plotly_dark", height=300,
                    yaxis_title=f"{NICE[sel]} ({UNITS[sel]})", xaxis_title="Time",
                    hovermode="x unified", margin=dict(t=20)
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # All pollutants table for that day
            hist_data = []
            for p in POLLUTANTS:
                if p in day_data.columns:
                    daily_avg = day_data[p].mean()
                    daily_min = day_data[p].min()
                    daily_max = day_data[p].max()
                    hist_data.append({
                        "Pollutant": NICE[p],
                        "Avg": f"{daily_avg:.1f}",
                        "Min": f"{daily_min:.1f}",
                        "Max": f"{daily_max:.1f}",
                        "Unit": UNITS[p]
                    })

            # Add AQI indices
            for aqi_type in ["us_aqi", "european_aqi"]:
                if aqi_type in day_data.columns:
                    daily_avg = day_data[aqi_type].mean()
                    hist_data.append({
                        "Pollutant": NICE[aqi_type],
                        "Avg": f"{daily_avg:.0f}",
                        "Min": f"{day_data[aqi_type].min():.0f}",
                        "Max": f"{day_data[aqi_type].max():.0f}",
                        "Unit": "AQI"
                    })

            hist_df = pd.DataFrame(hist_data)
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            # Compute approximate CPCB AQI for that day
            day_avg = {p: day_data[p].mean() for p in POLLUTANTS if p in day_data.columns}
            if day_avg:
                aqi_val, subs = compute_aqi(day_avg)
                if not np.isnan(aqi_val):
                    cat_i = int(cat_idx([aqi_val])[0])
                    dominant = max(subs, key=subs.get) if subs else "-"
                    st.markdown(f"""
                    <div class="aqi-card" style="background: {COLORS[cat_i]}20; border: 3px solid {COLORS[cat_i]}; margin-top: 1rem;">
                        <div style="font-size: 1rem; color: #8b949e; margin-bottom: 0.5rem;">Approximate CPCB AQI (Daily Average)</div>
                        <div style="font-size: 3rem; font-weight: 700; color: {COLORS[cat_i]};">{aqi_val:.0f}</div>
                        <div style="font-size: 1.3rem; font-weight: 600; color: {COLORS[cat_i]}; margin: 0.5rem 0;">{CATS[cat_i]}</div>
                        <div style="font-size: 0.9rem; color: #8b949e;">Dominant: {NICE.get(dominant, dominant)}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning(f"No data available for {selected_date}")

# ==================================================================== TAB 3: MODEL PERFORMANCE
with t3:
    st.subheader("Model Performance (Validation & Test)")

    # Load metrics
    metrics_df = pd.read_parquet(Path("metrics.parquet"))
    test_df = pd.read_parquet(Path("test_results.parquet"))

    # Summary stats
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Validation (20% of 2023-2024)")
        val_summary = metrics_df.groupby(metrics_df["target"].str.split("_h").str[0]).agg({
            "R2": "mean", "MAE": "mean", "skill": "mean"
        }).round(3)
        val_summary.index = [NICE.get(i, i) for i in val_summary.index]
        val_summary.columns = ["Avg R²", "Avg MAE", "Avg Skill vs Persistence"]
        st.dataframe(val_summary, use_container_width=True)

    with col2:
        st.markdown("#### Test Set (2025)")
        test_summary = test_df.groupby(test_df["target"].str.split("_h").str[0]).agg({
            "test_R2": "mean", "test_MAE": "mean", "test_skill": "mean"
        }).round(3)
        test_summary.index = [NICE.get(i, i) for i in test_summary.index]
        test_summary.columns = ["Avg R²", "Avg MAE", "Avg Skill vs Persistence"]
        st.dataframe(test_summary, use_container_width=True)

    # Heatmap: R2 by target and horizon
    st.markdown("#### Validation R² by Target × Horizon")
    metrics_df["base_target"] = metrics_df["target"].str.split("_h").str[0]
    metrics_df["horizon"] = metrics_df["target"].str.split("_h").str[1].astype(int)
    pivot = metrics_df.pivot(index="base_target", columns="horizon", values="R2")
    pivot.index = [NICE.get(i, i) for i in pivot.index]
    pivot.columns = [HORIZON_LABELS[c] for c in pivot.columns]

    fig = px.imshow(
        pivot, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdYlGn", zmin=0, zmax=1,
        labels=dict(x="Horizon", y="Target", color="R²"),
        title="Green = Good (R² → 1), Red = Poor (R² → 0)"
    )
    fig.update_layout(template="plotly_dark", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Detailed metrics table
    st.markdown("#### Detailed Validation Metrics")
    display_metrics = metrics_df.copy()
    display_metrics["Target"] = display_metrics["base_target"].map(lambda x: NICE.get(x, x))
    display_metrics["Horizon"] = display_metrics["horizon"].map(HORIZON_LABELS)
    display_metrics = display_metrics[["Target", "Horizon", "MAE", "RMSE", "R2", "skill"]].round(3)
    display_metrics.columns = ["Target", "Horizon", "MAE", "RMSE", "R²", "Skill"]
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)

# ==================================================================== TAB 4: ABOUT
with t4:
    st.subheader("About This Model")
    st.markdown("""
    ### Model Details
    - **Algorithm:** LightGBM (gradient boosting)
    - **Training Data:** Kaggle Delhi AQI 2023-2025 (hourly)
    - **Train Period:** 2023-2024 (17,376 samples)
    - **Test Period:** 2025 (8,759 samples)
    - **Features:** 184 time-series features (lags, rolling stats, temporal, seasonal)
    - **Targets:** 9 (7 pollutants + 2 AQI indices) × 7 horizons = 63 models

    ### Pollutants Modeled
    | Pollutant | Unit | Description |
    |---|---|---|
    | PM2.5 | µg/m³ | Fine particulate matter |
    | PM10 | µg/m³ | Coarse particulate matter |
    | CO | µg/m³ | Carbon monoxide |
    | NO2 | µg/m³ | Nitrogen dioxide |
    | SO2 | µg/m³ | Sulphur dioxide |
    | O3 | µg/m³ | Ozone |
    | Dust | µg/m³ | Dust particles |
    | US AQI | AQI | US EPA AQI |
    | EU AQI | AQI | European AQI |

    ### Forecast Horizons
    - 1h, 3h, 6h, 12h, 24h (1 day), 48h (2 days), 168h (7 days)

    ### Performance Notes
    - Short horizons (1-6h): High R² (0.7-0.95), beats persistence
    - Medium horizons (12-24h): Moderate R² (0.4-0.8)
    - Long horizons (48-168h): Lower R², persistence often competitive
    - Test set (2025) performance varies due to distribution shift

    ### Limitations
    - Trained on historical data only (no weather forecasts, no CAMS)
    - Does not account for policy changes, unusual events
    - Prediction intervals based on training residuals (may be optimistic)
    - **Not official CPCB data** - for indicative purposes only
    """)

    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #8b949e; font-size: 0.85rem;">
        <p>🌫️ <strong>Delhi AQI Forecaster</strong> | Built with Streamlit, LightGBM, Kaggle Data</p>
        <p>Data: Kaggle Delhi Air Quality 2023-2025 | Indicative only, not official CPCB</p>
    </div>
    """, unsafe_allow_html=True)