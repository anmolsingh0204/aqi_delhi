"""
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