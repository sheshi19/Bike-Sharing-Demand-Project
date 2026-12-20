# Bike-Sharing Demand Analysis & Forecasting

End-to-end exploratory data analysis, statistical hypothesis testing, leakage-free time-aware machine learning, interactive Streamlit dashboard, and automated PDF executive report for Capital Bikeshare hourly demand (Washington, D.C., 2011–2012).

## Business Problem

Bike-sharing operators face three connected operational challenges:
1. **Rush-hour stockouts & full docks:** Anticipating hourly demand so rebalancing crews reposition bikes before peaks.
2. **Maintenance planning:** Identifying consistently quiet windows so repairs avoid reducing peak-hour capacity.
3. **Casual-to-member conversion:** Knowing when non-members (`casual`) ride to focus membership campaigns on the highest-potential periods.

## Data & Citation

- **Dataset:** Bike Sharing Dataset, UCI Machine Learning Repository (ID `275`)
- **System & Period:** Capital Bikeshare, Washington, D.C., `2011-01-01` to `2012-12-31` (`17,379` hourly records in `hour.csv`, `731` daily records in `day.csv`)
- **Target relationship:** `cnt = casual + registered` (verified across 100% of rows; `3,292,679` total rides)
- **Dataset citation:** Fanaee-T, H. (2013). *Bike Sharing [Dataset]*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
- **Paper citation:** Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2, 113–127. https://doi.org/10.1007/s13748-013-0040-3

## Project Structure

```text
├── data/
│   ├── hour.csv              # Original hourly dataset (unmodified)
│   ├── day.csv               # Original daily dataset (unmodified)
│   ├── Readme.txt            # Original UCI dataset documentation
│   └── bikes_clean.csv       # Cleaned hourly dataset (17,379 × 28)
├── notebooks/
│   └── bike_analysis.ipynb   # Full EDA (9 charts), hypothesis test, ML, error analysis & experiments
├── bike_model.joblib         # Original preserved Random Forest model (compressed, 9.22 MB)
├── app.py                    # Interactive Streamlit dashboard & demand predictor (BikePulse)
├── generate_report.py        # Automated ReportLab PDF generator
├── report.pdf                # Generated executive report (3 pages)
├── requirements.txt          # Python dependencies (includes reportlab & ipykernel)
├── PROJECT_PLAN.md           # Project specification and checklist
├── .streamlit/config.toml    # Dashboard theme config
├── .gitignore                # Excludes .venv, caches, ZIP archives, temp files
└── README.md                 # Project overview & run instructions
```

## Preprocessing & Data-Quality Summary

- **Zero nulls, zero duplicates, 100% target integrity** (`cnt == casual + registered` for all `17,379` rows).
- **Verified season mapping:** Calendar inspection confirms `season` follows astronomical solstice/equinox dates (`1 = Winter`, `2 = Spring`, `3 = Summer`, `4 = Fall`), correcting a label swap in the raw UCI `Readme.txt`.
- **Temperature & weather unit restoration:** Restored normalized fields via `temp_c = temp * 47 - 8` (Jan avg `3.2 °C`, Jul avg `27.5 °C`, matching real D.C. climate vs. an unrealistic Jan avg of `9.7 °C` under `temp * 41`), `feels_like_c = atemp * 66 - 16`, `humidity_pct = hum * 100`, and `wind_speed = windspeed * 67`.
- **Missing-hours audit:** `165` of `17,544` expected hours (`0.94%`) are absent, clustering on outage/storm dates such as `2012-10-29` (`23` missing hrs) and `2012-10-30` (`13` missing hrs, Hurricane Sandy), `2011-01-26`/`27` (`24` missing hrs, winter storm), and `2011-08-27`/`28` (`13` missing hrs, Hurricane Irene).
- **Sensor anomalies retained & documented:** `22` rows with `humidity_pct == 0%` (all on `2011-03-10`), `2,180` rows with `wind_speed == 0`, and only `3` hours of `Heavy rain / storm` (`weathersit == 4`).

## Statistical Analysis

- **Test:** Two-sided **Mann–Whitney U test** comparing daily total rides on working days (`n = 500`, median `4,582`) vs. weekends/holidays (`n = 231`, median `4,459`) at significance level `α = 0.05`.
- **Result:** `U = 61,893.0`, `p = 0.1186 > 0.05`.
- **Conclusion:** **Fail to reject the null hypothesis (`H₀`).** There is insufficient statistical evidence that the daily total ride distributions differ (note: this does *not* prove both distributions are identical). Combined with hourly EDA, **intra-day timing** — not total daily volume — drives station rebalancing.

## Machine-Learning Methodology & Results

- **Target:** `cnt` (total hourly rides).
- **Features (12):** `hr`, `workingday`, `holiday`, `weekday`, `mnth`, `season`, `yr`, `weathersit`, `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`.
- **Leakage prevention:** `casual`, `registered`, `instant`, `dteday`, and `cnt` are strictly excluded from inputs.
- **Chronological split:** Train on `2011-01-01` to `2012-08-31` (`14,491` hours); test on unseen `2012-09-01` to `2012-12-31` (`2,888` hours). Predictions are clipped at `0` (non-negative ride counts).

| Model | MAE | RMSE | R² | MAE vs. Baseline |
|---|---:|---:|---:|---:|
| Baseline (`hr × workingday` mean) | 94.78 | 138.53 | 0.59 | — |
| Linear Regression (one-hot encoded) | 97.25 | 132.31 | 0.63 | -2.6% |
| **Random Forest (`bike_model.joblib`, deployed)** | **47.87** | **73.40** | **0.89** | **+49.5%** |
| *Exp:* RF (`casual + registered` summed) | *48.90* | *74.29* | *0.88* | *+48.4%* |
| *Exp:* RF (`log1p` target) | *50.81* | *77.79* | *0.87* | *+46.4%* |
| *Exp:* HistGradientBoosting (+ cyclical `hr`) | *43.00* | *66.12* | *0.91* | *+54.6%* |

**Why does Linear Regression have worse MAE (`97.25`) than the Baseline (`94.78`) despite better RMSE (`132.31`) & R² (`0.63`)?**  
Additive OLS shares one set of `hr` coefficients across all day types, so it hallucinates commuter demand on weekend `08:00` (`MAE 259.8` vs. Baseline `72.5`) and produces `22` negative raw predictions overnight (`MAE` wins for Baseline on `52.5%` of hours; median AE `59.5` vs. `69.1`). However, Linear Regression accounts for 2012 growth and weather (working-day mean bias `+3.5` vs. Baseline `+66.5`), cutting extreme misses (`|err| > 400`) from `43` to `16` hours — which improves squared-error metrics (**RMSE** and **R²**).

**Deployed model choice:** `RandomForestRegressor` (`n_estimators=100`, `min_samples_leaf=3`, `random_state=42`) stays deployed in `bike_model.joblib` for clean compatibility across the notebook, dashboard, and PDF generator. `HistGradientBoostingRegressor (+ cyclical hr)` is documented as the top experimental model and a prime candidate for future promotion after `TimeSeriesSplit` tuning.

## Key Findings

- **Scale & growth:** **`3,292,679`** total rides (`4,504`/day average), growing **`+64.9%`** from 2011 (`1,243,103`) to 2012 (`2,049,576`). Every single month grew year-on-year, ranging from **`+41.3%` (June)** to **`+157.4%` (March)** (`+153.3%` Jan, `+113.9%` Feb, `+41.7%` Dec).
- **Two distinct daily curves:** Working days peak at **`08:00` (`477.0/hr`)** and **`17:00–18:00` (`525.3` / `492.2/hr`)** driven by registered members (`454.7` / `468.4` / `441.8`), while weekends/holidays peak broadly at **`13:00` (`372.7/hr`)**. Overnight **`03:00–05:00`** drops below `25.8/hr` (`5.4/hr` at `04:00` on working days).
- **Casual rider surge:** Overall casual share is **`18.8%`**. On weekend/holiday afternoons (`12:00–16:00`), casual riders average **`133.5 rides/hr`** (`126.2–139.6`) — **`5.2×`** their working-day overall average (`25.6 rides/hr`).
- **Weather sensitivity:** Hourly demand drops **`45.5%`** in light rain/snow (`111.6/hr`, `n = 1,419`) vs. clear weather (`204.9/hr`, `n = 11,413`). Demand peaks around `26–34 °C` (`325.9–335.7/hr`).
- **Extreme days:** Busiest day was **`2012-09-15`** (`8,714` rides, Saturday); quietest was **`2012-10-29`** (`22` rides, Hurricane Sandy).
- **Largest model errors:** Light rain/snow (`MAE = 68.6` vs. `47.2` clear) and calendar edge cases — unofficial bridge days coded `workingday=1` (`2012-12-24`, `2012-11-23`, `2012-12-26`) and Veterans Day observed (`2012-11-12`, `holiday=1`, `540` actual rides).

## Dashboard (`app.py`)

Interactive Streamlit + Plotly application (**BikePulse**) with Day/Night themes across three views:
1. **Overview:** Filterable KPIs (Year, Season, Day Type, Weather), demand profile curves, category donut chart, extremes/anomalies feed, weather/temperature impact, weekly heatmap, and Pearson correlation matrix.
2. **Demand Predictor:** Four operational presets, zero-leakage controls with full observed weather ranges (`temp_c: -7 to 39 °C`, `wind_speed: 0 to 57`), optional astronomical-season & feels-like overrides, 24-hour forecast curve with Maintenance (`<60/hr`) and Peak Rush (`450+/hr`) zones, and A/B scenario pinning.
3. **Model & Insights:** Evaluation metrics (live Baseline & `bike_model.joblib` scoring + offline notebook benchmarks, zero regressors trained at runtime), feature importance chart, Oct 1–7, 2012 test-week validation, interactive Error Explorer, and dynamic operational recommendations.

> **Disclaimer:** Dashboard predictions are estimates trained on historical **2011–2012 Washington, D.C.** data and are **not guaranteed future demand**.

## Installation & How to Run

1. **Create a clean virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the analysis notebook (optional — already executed and saved):**
   ```bash
   jupyter notebook notebooks/bike_analysis.ipynb
   ```
4. **Regenerate the executive PDF report:**
   ```bash
   python generate_report.py
   ```
5. **Launch the interactive Streamlit dashboard:**
   ```bash
   streamlit run app.py
   ```

## Limitations

- Historical 2011–2012 Washington, D.C. data only (pre-e-bike era; single city).
- System-wide hourly totals only — no station-level origin/destination counts.
- `165` missing outage hours (`0.94%`), `22` zero-humidity rows (`2011-03-10`), `2,180` zero-wind rows, and `3` heavy-rain/storm hours.
- Feature importances and weather comparisons indicate predictive associations, not causal effects.
