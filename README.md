# 🌫️ Delhi Air Quality Forecaster

**End-to-end ML pipeline for 7-day air quality forecasting in Delhi** — from raw CAMS reanalysis to live Streamlit dashboard with paper-ready artifacts.

## 🎯 Features

- **7-day forecasts** for 7 pollutants (PM2.5, PM10, NO₂, SO₂, CO, O₃, Dust) at daily **min/median/max**
- **Kaggle calibration** — scales CAMS model output to ground truth where correlation ≥ 0.5
- **Per-target model selection** — Ridge / RandomForest / LightGBM chosen via time-series CV
- **Change-from-today formulation** — inherently bounds errors against persistence baseline
- **80% prediction intervals** from held-out residuals
- **Live Streamlit dashboard** with 5 tabs: Forecast, By Pollutant, Heatmaps, Backtest, Model Report
- **Auto-refresh every 3 hours** from Open-Meteo API
- **Paper artifacts** — LaTeX tables, PDF figures, macro definitions for IEEE paper
- **One-click Colab → Streamlit Cloud deployment**

## 📁 Project Structure

```
aqi_delhi_project/
├── AQI_Delhi_Colab.py          # 🎯 MAIN: Single Colab cell - run this!
├── core.py                     # Pipeline: fetch, clean, train, forecast
├── app.py                      # Streamlit dashboard
├── requirements.txt            # Python dependencies
├── .streamlit/config.toml      # Streamlit theme & server config
├── paper/
│   ├── paper.tex               # IEEE conference paper template
│   ├── references.bib          # Bibliography
│   ├── numbers.tex             # Auto-generated macros (\todayAQI, \bestPollutant, etc.)
│   ├── fig_forecast.pdf/png    # 7-day forecast chart
│   ├── fig_skill.pdf/png       # Skill heatmap
│   ├── fig_heat.pdf/png        # PM2.5 hour×month heatmap
│   ├── table_metrics.tex       # Full metrics table
│   ├── table_calib.tex         # Calibration factors
│   ├── table_forecast.tex      # Forecast values
│   └── table_skill.tex         # Skill by pollutant/horizon
└── data/                       # Created at runtime
    ├── raw/                    # Raw parquet (CAMS, ERA5, Kaggle)
    └── clean/                  # Cleaned parquet (hourly, daily, weather)
```

## 🚀 Quick Start: Run in Google Colab

1. **Open** [colab.research.google.com](https://colab.research.google.com) → New Notebook
2. **Copy-paste** the entire contents of `AQI_Delhi_Colab.py` into a single cell
3. **Press Shift+Enter** — wait 10–15 minutes
4. **Optional:** Add Kaggle credentials at top of cell for auto-download, or upload CSV when prompted
5. **Get live URL** — last output shows `🎉 LIVE APP: https://xxx.trycloudflare.com`
6. **Download ZIP** — auto-downloads `aqi_delhi_deploy.zip` for permanent hosting

## 🌐 Permanent Deployment (Free, 3 minutes)

```bash
# 1. Unzip the downloaded file
unzip aqi_delhi_deploy.zip

# 2. Create public GitHub repo, push ALL files (including .streamlit/)
git init && git add . && git commit -m "Delhi AQI Forecaster"
git remote add origin https://github.com/YOURUSER/YOURREPO.git
git push -u origin main

# 3. Deploy on Streamlit Cloud
#    → https://share.streamlit.io → New app → Select repo → Main file: app.py → Deploy
#    → Live at https://your-app.streamlit.app (free forever)
```

## 📊 Dashboard Tabs

| Tab | Description |
|-----|-------------|
| **📅 Next 7 Days** | AQI cards with CPCB colors, sub-index heatmap, full pollutant table |
| **📈 By Pollutant** | History + forecast chart with 80% bands, CSV download, skill table |
| **🔥 Heatmaps** | Hour×Month, Year×DayOfYear, Pollutant-Weather correlation, CAMS hourly |
| **🎯 Backtest** | Actual vs Model vs Persistence on held-out 20% data, error distributions |
| **📋 Model Report** | Skill heatmap, full metrics, calibration table, cleaning report, feature importance |

## 🔬 Methodology

### Data Sources
- **CAMS Reanalysis** (Open-Meteo Air Quality API): Hourly 7 pollutants, ~11 km grid, 2023–present
- **ERA5 Weather** (Open-Meteo Archive API): T, RH, WS, Pressure, Precipitation
- **Kaggle Delhi AQI 2023–2025**: Daily ground measurements for calibration

### Pipeline
1. **Fetch** 2 years of hourly data in 364-day chunks
2. **Clean**: dedupe → reindex → remove negatives → cap spikes (1.5×P99.95) → interpolate ≤6h gaps
3. **Aggregate** to daily min/median/max/mean (require ≥18 valid hours)
4. **Calibrate**: For each pollutant, compute Pearson ρ and median ratio vs Kaggle; apply scaling if ρ ≥ 0.5
5. **Features**: Current stats, lags (1,2,3,7), rolling means/std (3,7,14), weather (now + forecast), temporal (sin/cos), Delhi flags (stubble, winter, summer)
6. **Targets**: Δ = future value − today's value (bounds error vs persistence)
7. **Models**: Ridge / RF / LightGBM per target, selected via TimeSeriesSplit(5) on train (80%)
8. **Forecast**: 7 days × 7 pollutants × 3 stats = 147 predictions with 80% intervals
9. **Backtest**: Held-out 20% chronological split
10. **Save**: Model bundle (joblib), Parquet artifacts, JSON metadata

### Approximate CPCB AQI
- PM2.5/PM10/NO₂/SO₂: 24h median → sub-index via CPCB breakpoints
- O₃/CO: 0.85 × daily max (8h proxy) → sub-index
- Overall AQI = max sub-index (if PM2.5 or PM10 present)
- **Indicative only** — not an official CPCB bulletin

## 📝 Paper Writing

The `paper/` folder contains everything needed for an IEEE conference paper:

```latex
% In your paper.tex:
\input{paper/numbers}  % Defines \todayAQI, \bestPollutant, \bestSkill, etc.

% Tables (auto-generated):
\input{paper/table_metrics}
\input{paper/table_calib}
\input{paper/table_forecast}
\input{paper/table_skill}

% Figures:
\includegraphics{paper/fig_forecast}
\includegraphics{paper/fig_skill}
\includegraphics{paper/fig_heat}
```

**Authors**: Anmol Singh, Ujjwal Singh, Navket Sharma, Beerpal Singh  
Update affiliations/emails in `paper/paper.tex` before submitting.

## ⚙️ Configuration

Edit these at the top of `AQI_Delhi_Colab.py`:

```python
KAGGLE_USERNAME = ""          # For auto-download
KAGGLE_KEY = ""               # For auto-download
KAGGLE_CSV_PATH = ""          # Local CSV path
DATE_COL = ""                 # Force date column name
TARGET_COL = ""               # Force AQI column
CALIBRATE_TO_KAGGLE = True    # Enable/disable calibration
MIN_CORR_FOR_CALIBRATION = 0.5 # Correlation threshold
```

## 📦 Dependencies

```
numpy, pandas, scikit-learn, joblib, lightgbm
requests, streamlit, plotly, pyarrow, tqdm, kaggle
```

## 🐛 Troubleshooting

| Issue | Fix |
|-------|-----|
| Kaggle download fails | Upload CSV manually when prompted in Colab |
| LightGBM import error | Pipeline falls back to Ridge + RF automatically |
| Tunnel URL not showing | Check Colab logs; use `http://localhost:8501` with port forwarding |
| Live fetch fails | App falls back to training-time forecast; shows warning |
| Streamlit Cloud deploy fails | Ensure `.streamlit/config.toml` is in repo (create via "Add file" if hidden) |

## 📄 License

MIT License — Free for academic and commercial use.

## 🙏 Acknowledgments

- **CAMS/ERA5** via [Open-Meteo](https://open-meteo.com/) (Copernicus Programme)
- **Delhi AQI Dataset** by [Suman Bera](https://www.kaggle.com/datasets/sumanbera19/delhi-air-quality-dataset-20232025-aqi-data) on Kaggle
- **CPCB** for AQI breakpoints and methodology
- Open-source: scikit-learn, LightGBM, Streamlit, Plotly, Pandas, NumPy

---

**Built for research, education, and public awareness.**  
*Data is model output (CAMS), not regulatory measurements. Use for indicative purposes only.*