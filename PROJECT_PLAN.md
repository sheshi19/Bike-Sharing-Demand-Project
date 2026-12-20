# Bike-Sharing Demand Analysis & Forecasting — Project Plan, Structure, Process & Rules

> **Source Specification:** `Bike_Sharing_Demand_Project_Student_Guide (1).docx` (Prepared by S Santhosh Kumar, System & AI Architect)  
> **Dataset:** Bike Sharing Dataset, UCI Machine Learning Repository (Dataset ID `275`) — Capital Bikeshare, Washington, D.C. (2011–2012)  
> **Citation:** Fanaee-T, H. (2013). *Bike Sharing [Dataset]*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894

---

## 1. Project Overview & Business Objectives

- **Project Type:** Exploratory Data Analysis (EDA) + Regression Forecasting + Interactive Dashboard + Business Report
- **Dataset Size:** ~17,379 hourly records (`hour.csv`) and 731 daily records (`day.csv`), covering years 2011–2012
- **Tools & Stack:** Python (`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `streamlit`, `plotly`, `joblib`, `ucimlrepo`), Google Colab / Jupyter Notebook, Streamlit, Git/GitHub
- **Suggested Timeline:** ~2–3 weeks part-time (16 days across 6 milestones)

### Business Problems Addressed
1. **Empty or full stations at rush hour:** Predict hourly demand so operations knows when to rebalance bikes between stations.
2. **Maintenance planning:** Identify quiet hours and seasons so repairs do not take bikes off the road during peak demand.
3. **Growing casual riders:** Identify when casual (non-member) riders ride to target membership conversion campaigns.

### Eight Core Questions Every Analysis Must Answer
1. How many rides happen per day on average, and how much did usage grow from 2011 to 2012?
2. At what hours is demand highest? Is the pattern different on working days and weekends?
3. How do casual riders and registered members differ in when they ride?
4. How do season, month, temperature, humidity, and weather affect demand?
5. Which days were unusually busy or quiet, and why?
6. Can we predict hourly demand accurately? Which factors matter most?
7. Where does the model make its biggest mistakes?
8. What should the operations team do differently based on your findings?

---

## 2. Required Project Folder Structure

Follow this exact repository layout specified in Section 4.1 of the guide:

```text
bike-demand/
├── data/
│   ├── hour.csv              # Original download (NEVER edit)
│   ├── day.csv               # Original daily dataset (reference / stretch goal)
│   └── bikes_clean.csv       # Cleaned hourly dataset created in Milestone 2
├── notebooks/
│   └── bike_analysis.ipynb   # Full EDA, modeling, evaluation & error analysis notebook
├── bike_model.joblib         # Trained regression model saved in Milestone 4
├── app.py                    # Interactive Streamlit dashboard (Milestone 5)
├── requirements.txt          # Python package dependencies
├── README.md                 # Project summary, citation, run instructions, results
└── report.pdf                # Final 2–3 page report (or 6–8 slides) (Milestone 6)
```

---

## 3. Strict Rules, Regulations & Guidelines

### Modeling & Data Integrity Rules (Non-Negotiable)
1. **No Data Leakage (`Rule 1`):**
   - `cnt = casual + registered`. **NEVER** use `casual` or `registered` as input features when predicting `cnt`.
   - **NEVER** use `instant` (row index) or `dteday` (raw date string) as model inputs.
   - Allowed input features: `hr`, `workingday`, `holiday`, `weekday`, `mnth`, `season`, `yr`, `weathersit`, `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`.
2. **Time-Based Train/Test Split Only (`Rule 2`):**
   - **NEVER** use a random train/test split on time-ordered data.
   - Train on earlier dates and test on later dates:
     - `train`: `date < 2012-09-01`
     - `test`: `date >= 2012-09-01` (last 4 months of 2012)
3. **Preserve Raw Data:**
   - Never edit `hour.csv` or `day.csv` directly. Write all transformations into `bikes_clean.csv`.
4. **Keep Numeric & Readable Columns Together:**
   - Use readable columns (`season_name`, `weather`, `day_name`, `day_type`, `year`, `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`) for charts and reports.
   - Keep numeric columns (`season`, `weathersit`, `hr`, `weekday`, `mnth`, etc.) for modeling.
5. **Proper Categorical Handling for Linear Models:**
   - One-hot encode categorical columns (`hr`, `weathersit`, `season`, `weekday`, `mnth`) with `drop_first=True` before fitting `LinearRegression`.
6. **Non-Negative Predictions:**
   - Clip predictions at `0` (`np.clip(y_pred, 0, None)`) inside the evaluation function so linear models cannot produce negative ride counts.
7. **Always Beat and Report a Baseline:**
   - Every model comparison table must include the time-split Baseline (mean `cnt` by `hr` and `workingday` from the training period).
8. **Statistical & Visual Honesty:**
   - Every chart must answer one of the 8 core questions and have a **one-sentence, number-backed finding** underneath it (avoid vague claims; include exact percentages/counts and sample sizes).
   - When grouping by rare categories (e.g., `weathersit == 4` Heavy rain/storm), display the hour count (`hours`) alongside the average so small-sample averages are not overstated.
   - Do not treat correlation alone as proof of importance or causation (e.g., `hr` has a non-linear bimodal relationship with `cnt`).
   - Do not fabricate or extrapolate results; state limitations transparently.
9. **Academic Integrity & Attribution:**
   - Cite the UCI dataset (`Fanaee-T, 2013`, DOI `10.24432/C5W894`) and check its license.
   - Write your own code and explanations; credit any external ideas adapted from Kaggle/GitHub.
10. **Deployment & Size Constraints:**
    - Keep `bike_model.joblib` under GitHub's 100 MB limit (if needed, reduce `n_estimators` to `100` or set `max_depth=15`).
    - Document any fixed predictor defaults in `app.py` / `README.md` (e.g., `wind_speed=10`, `feels_like_c=temp`, `yr=1`).

---

## 4. Data Dictionary & Known Quirks

| Column | Meaning | Notes / Conversion Formula |
|---|---|---|
| `instant` | Row index | Exclude from models |
| `dteday` | Date (`YYYY-MM-DD`) | Convert to `datetime` (`date`); exclude raw string from models |
| `season` | Season code | `1`: Winter, `2`: Spring, `3`: Summer, `4`: Fall |
| `yr` | Year code | `0`: 2011, `1`: 2012 |
| `mnth` | Month | `1` to `12` |
| `hr` | Hour of day | `0` to `23` (`hour.csv` only) |
| `holiday` | Public holiday | `1`: yes, `0`: no |
| `weekday` | Day of week | `0`: Sunday … `6`: Saturday |
| `workingday` | Working day | `1`: neither weekend nor holiday, `0`: otherwise |
| `weathersit` | Weather situation | `1`: Clear/partly cloudy, `2`: Mist/cloudy, `3`: Light rain/snow, `4`: Heavy rain/ice/storm |
| `temp` | Scaled temperature (0–1) | `temp_c = temp * 47 - 8` (°C) |
| `atemp` | Scaled feels-like temp (0–1) | `feels_like_c = atemp * 66 - 16` (°C) |
| `hum` | Scaled humidity (0–1) | `humidity_pct = hum * 100` (%) |
| `windspeed` | Scaled wind speed (0–1) | `wind_speed = windspeed * 67` |
| `casual` | Non-member rides | **Leakage** — never use as input |
| `registered` | Member rides | **Leakage** — never use as input |
| `cnt` | **Target:** Total rides | `cnt = casual + registered` |

### Five Key Data Quirks to Handle
1. **Coded categories:** Map numbers to labels for charts; one-hot encode for linear models.
2. **Scaled weather metrics:** Convert `temp`, `atemp`, `hum`, and `windspeed` back to real units.
3. **Missing hours:** 2 full years = `731 × 24 = 17,544` hours, but `hour.csv` has fewer rows. Measure missing hours, inspect dates/clusters, and document in limitations (no imputation required).
4. **Target leakage:** `cnt = casual + registered` — drop `casual` and `registered` from features.
5. **Scope limitation:** Data covers 2011–2012 in one city (Washington, D.C.) without station-level detail — state explicitly in limitations.

---

## 5. End-to-End Process & Project To-Do List

### Phase 0: Environment & Structure Setup
- [ ] Create directory structure (`data/`, `notebooks/`).
- [ ] Create `requirements.txt` with `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`, `streamlit`, `plotly`, `joblib`, `ucimlrepo`.
- [ ] Install and verify all packages locally or in Google Colab.
- [ ] Initialize Git repository (if tracking locally for GitHub push).

### Milestone 1: Get & Inspect the Data (Suggested: Day 1)
- [ ] Download UCI Bike Sharing Dataset (`hour.csv`, `day.csv`, `Readme.txt`) via UCI website (Option A) or `ucimlrepo` (`fetch_ucirepo(id=275)`, Option B).
- [ ] Place raw `hour.csv` and `day.csv` into `data/` (do not modify raw files).
- [ ] Read `Readme.txt` once to verify all column definitions.
- [ ] Create `notebooks/bike_analysis.ipynb` with the 8 core business questions at the top.
- [ ] Run initial checks: `df.shape`, `df.info()`, `df.describe().round(2)`, `df.isna().sum().sum()`, `df.duplicated().sum()`.
- [ ] Verify sanity check: `(df["cnt"] == df["casual"] + df["registered"]).all()`.
- [ ] Write the data dictionary in your own words in a markdown cell.

### Milestone 2: Clean & Prepare Data (Suggested: Days 2–3)
- [ ] Copy raw dataframe (`bikes = df.copy()`).
- [ ] Parse `date = pd.to_datetime(bikes["dteday"])` and build `datetime = date + pd.to_timedelta(hr, unit="h")`.
- [ ] Add readable label columns: `year`, `season_name`, `weather`, `day_name`, `day_type`.
- [ ] Convert scaled weather values to real units: `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`.
- [ ] Audit missing hours against `pd.date_range(min, max, freq="h")` (expected 17,544 hours); print count and top days with missing hours, and document findings.
- [ ] Save cleaned dataset to `data/bikes_clean.csv`.

### Milestone 3: Exploratory Data Analysis (Suggested: Days 4–7)
- [ ] Calculate and print headline KPIs:
  - Total rides (2 years)
  - Average rides per day
  - Casual riders' share (%)
  - Year-on-year growth (`2012` vs. `2011`)
  - Busiest hour on average
  - Busiest day and quietest day (research/explain real-world events on those dates)
- [ ] Chart 1 — **Hourly pattern by day type:** Line plot of average `cnt` by `hr` split by `day_type`.
- [ ] Chart 2 — **Casual vs. Registered comparison:** Line plots of `casual` and `registered` by `hr`, faceted by `day_type`.
- [ ] Chart 3 — **Monthly / Seasonal YoY growth:** Grouped bar plot of monthly total `cnt` for `2011` vs. `2012`.
- [ ] Chart 4 — **Weather impact:** Aggregated table with hour counts (`hours`) and `avg_rides`, plus bar chart of average `cnt` by `weather`.
- [ ] Chart 5 — **Temperature impact:** Line plot of average `cnt` across 2 °C `temp_band` groups.
- [ ] Chart 6 — **Weekly rhythm heatmap:** Weekday (`Monday`–`Sunday`) × Hour (`0`–`23`) heatmap of average `cnt`.
- [ ] Chart 7 — **Numeric correlation heatmap:** Correlation matrix of `cnt`, `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`, `hr` (with note on non-linearity of `hr`).
- [ ] Statistical test (optional/recommended): Daily-level Mann–Whitney U test (`scipy.stats.mannwhitneyu`) comparing working days vs. weekends/holidays.
- [ ] Write a **one-sentence, number-backed finding** directly under every chart.

### Milestone 4: Forecasting Models & Error Analysis (Suggested: Days 8–11)
- [ ] Define leakage-free `features` list (`hr`, `workingday`, `holiday`, `weekday`, `mnth`, `season`, `yr`, `weathersit`, `temp_c`, `feels_like_c`, `humidity_pct`, `wind_speed`) and `target = "cnt"`.
- [ ] Perform time-based split at `cutoff = pd.Timestamp("2012-09-01")`.
- [ ] Implement `evaluate(name, y_true, y_pred)` clipping predictions at `0` and computing **MAE**, **RMSE**, and **R²**.
- [ ] Build **Baseline:** Average `cnt` per `(hr, workingday)` on `train`, evaluated on `test`.
- [ ] Build **Model 1 (`LinearRegression`):** One-hot encode `["hr", "weathersit", "season", "weekday", "mnth"]` (`drop_first=True`), fit on `train`, evaluate on `test`.
- [ ] Build **Model 2 (`RandomForestRegressor`):** Fit (`n_estimators=200`, `min_samples_leaf=3`, `random_state=42`, `n_jobs=-1`), evaluate on `test`.
- [ ] Produce a **Model Comparison Table** (`Baseline`, `Linear regression`, `Random forest`) showing MAE, RMSE, and R², and verify both ML models beat the baseline.
- [ ] Plot **One-week Actual vs. Predicted** (`2012-10-01` to `2012-10-08`) comparing Actual, Random Forest, and Baseline.
- [ ] Plot **Feature Importance** horizontal bar chart from the Random Forest model.
- [ ] Perform **Error Analysis:** Group absolute errors on `test` by `weather` and `day_type`, inspect the top 10 worst-predicted hours, and write findings explaining why errors occurred.
- [ ] Run "what-if" scenario checks (varying one input at a time, e.g., clear vs. light rain at 8 am).
- [ ] Save the trained model to `bike_model.joblib` (verify file size < 100 MB for GitHub).

### Milestone 5: Interactive Streamlit Dashboard (Suggested: Days 12–14)
- [ ] Create `app.py` with `st.set_page_config(page_title="Bike-Sharing Demand", layout="wide")`.
- [ ] Load `data/bikes_clean.csv` using `@st.cache_data` and `bike_model.joblib` using `@st.cache_resource`.
- [ ] Implement sidebar multiselect filters for `Year` (`[2011, 2012]`) and `Season` (`["Winter", "Spring", "Summer", "Fall"]`) with empty-state warning (`st.stop()`).
- [ ] Render 4 KPI metric cards (`Total rides`, `Avg rides per day`, `Casual share`, `Busiest hour`).
- [ ] Render interactive Plotly charts that respond to filters:
  - Average rides by hour (`day_type` lines)
  - Average rides per hour by weather (bar chart)
  - Daily rides trend over time (line chart)
- [ ] Build the **What-if Demand Predictor** section (`hour`, `day_type`, `weather`, `temp_c`, `humidity_pct`, `month` -> auto-mapped `season`) displaying predicted rides and noting any fixed input assumptions.
- [ ] Test locally via `streamlit run app.py` and verify filters, charts, and predictor work cleanly.

### Milestone 6: Report, README & GitHub Delivery (Suggested: Days 15–16)
- [ ] Write `report.pdf` (2–3 pages or 6–8 slides) following the required 7-section structure:
  1. **Summary** (3 sentences: question, main finding, top recommendation)
  2. **Data** (source & citation, period, size, cleaning steps, missing hours)
  3. **Demand patterns** (3–4 charts: hourly by day type, rider types, seasonal growth, weather)
  4. **Prediction model** (approach, time split, comparison table vs. baseline, one-week chart, error analysis)
  5. **Recommendations** (3 recommendations in `Finding → Evidence → Action → Impact` format)
  6. **Limitations** (2011–2012 data, one city, missing hours, no station-level data, association vs. causation)
  7. **Next steps** (improvements with more time or richer data)
- [ ] Write `README.md` following the Section 9.3 template (overview, UCI dataset citation + DOI, setup & run commands, results table, key findings, limitations).
- [ ] Prepare a 5-minute walkthrough (optional for presentation: 0:00–0:30 problem, 0:30–2:00 key patterns, 2:00–3:00 model vs. baseline, 3:00–4:00 live dashboard demo, 4:00–5:00 recommendations & limitations).
- [ ] Push complete project to GitHub (and optionally deploy to Streamlit Community Cloud).

---

## 6. Optional Stretch Goals (Section 10)

Pick one or two after completing Milestones 1–6:
- [ ] **Separate User Models:** Predict `casual` and `registered` separately with two Random Forests, sum predictions, and compare against predicting `cnt` directly.
- [ ] **Log-Transformed Target:** Train on `np.log1p(cnt)`, invert with `np.expm1()`, and compare MAE/RMSE.
- [ ] **Cyclical Time Features:** Add `sin(2π · hr / 24)` and `cos(2π · hr / 24)` and check if Linear Regression improves.
- [ ] **Lag Features:** Add past demand features (e.g., `cnt.shift(24)`) ensuring strictly past-only values (no leakage).
- [ ] **Gradient Boosting:** Train `HistGradientBoostingRegressor` and compare against Random Forest.
- [ ] **Hyperparameter Tuning:** Tune `max_depth` and `min_samples_leaf` using `TimeSeriesSplit` cross-validation.
- [ ] **Daily Forecasting:** Repeat modeling at daily granularity using `day.csv`.
- [ ] **Anomaly Detection:** Flag days with extreme prediction residuals and investigate real-world causes.
- [ ] **Dashboard Enhancement:** Expose sliders for fixed predictor defaults (`wind_speed`, `feels_like_c`, `year`).

---

## 7. Self-Assessment Rubric & Final Submission Checklist

### Marking Rubric Weights (Section 11)
| Area | Weight | Standard for Excellent Work |
|---|---|---|
| Data understanding & cleaning | 20% | Every column explained; units converted; quality checks and missing hours documented |
| Exploratory analysis | 25% | Clear charts, each answering a question, with specific, number-backed findings |
| Modelling | 25% | No leakage; time-based split; baseline; at least two models; honest evaluation and error analysis |
| Dashboard | 15% | Works, filters update charts, predictor gives sensible answers |
| Report & communication | 15% | Clear story, actionable recommendations, limitations stated, README and citation included |

### Final Pre-Submission Checklist (Section 11.1)
- [ ] Notebook (`notebooks/bike_analysis.ipynb`) runs top-to-bottom without errors (`Restart and run all`)
- [ ] Markdown cells explain each step in plain English
- [ ] Zero leakage columns (`casual`, `registered`, `instant`, `dteday`) used as model inputs
- [ ] Model comparison table includes the Baseline
- [ ] Streamlit dashboard (`app.py`) runs cleanly locally (`streamlit run app.py`)
- [ ] Report (`report.pdf`) includes summary, findings, recommendations, and limitations
- [ ] `README.md` includes UCI dataset citation and exact run instructions
- [ ] All required deliverables pushed to GitHub
