"""Canonicalized Bike-Sharing Demand Operations Dashboard (FinEdge-Inspired UI & Day/Night Modes).

Follows PROJECT_PLAN.md specifications:
- Zero data leakage (casual, registered, instant, dteday excluded from model inputs)
- Canonical time-based evaluation split (train < 2012-09-01, test >= 2012-09-01)
- Non-negative prediction clipping and rare-sample transparency
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================================================
# CANONICAL PROJECT CONSTANTS & CONTRACTS (PROJECT_PLAN.md)
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bikes_clean.csv"
MODEL_PATH = BASE_DIR / "bike_model.joblib"
REPORT_PATH = BASE_DIR / "report.pdf"

FEATURE_ORDER = [
    "hr",
    "workingday",
    "holiday",
    "weekday",
    "mnth",
    "season",
    "yr",
    "weathersit",
    "temp_c",
    "feels_like_c",
    "humidity_pct",
    "wind_speed",
]
FORBIDDEN_FEATURES = {"casual", "registered", "instant", "dteday", "cnt"}
assert FORBIDDEN_FEATURES.isdisjoint(FEATURE_ORDER), "Data leakage column detected in FEATURE_ORDER!"

CAT_COLS_LINEAR = ["hr", "weathersit", "season", "weekday", "mnth"]
SPLIT_CUTOFF = pd.Timestamp("2012-09-01")
EXPECTED_HOURS_2YRS = 731 * 24  # 17,544 expected hours across 2011-2012
DATASET_CITATION = (
    "Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository (ID 275). "
    "https://doi.org/10.24432/C5W894 · "
    "Fanaee-T, H., & Gama, J. (2013). Progress in Artificial Intelligence, 2, 113–127. "
    "https://doi.org/10.1007/s13748-013-0040-3"
)

WEATHER_OPTIONS = {
    1: "Clear / Partly Cloudy",
    2: "Mist / Cloudy",
    3: "Light Rain / Snow",
    4: "Heavy Rain / Storm",
}

WEATHER_CHART_ORDER = [
    "Clear",
    "Mist / cloudy",
    "Light rain / snow",
    "Heavy rain / storm",
]

SEASON_ORDER = ["Winter", "Spring", "Summer", "Fall"]
DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKEND_DAYS = {"Saturday", "Sunday"}
WEEKDAY_MAP = {
    "Sunday": 0,
    "Monday": 1,
    "Tuesday": 2,
    "Wednesday": 3,
    "Thursday": 4,
    "Friday": 5,
    "Saturday": 6,
}
MONTH_TO_SEASON = {
    12: 1, 1: 1, 2: 1,
    3: 2, 4: 2, 5: 2,
    6: 3, 7: 3, 8: 3,
    9: 4, 10: 4, 11: 4,
}
MONTH_NAMES = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}

NAV_ITEMS = [
    "🏠  Overview",
    "🎯  Demand Predictor",
    "📈  Model & Insights",
]

SCENARIO_PRESETS = {
    "☀️ Morning Rush": dict(hour=8, weekday="Wednesday", wx=1, temp=22, hum=55, wind=10, month=6, holiday=False, year=2012),
    "🌧️ Rainy Commute": dict(hour=17, weekday="Tuesday", wx=3, temp=15, hum=88, wind=18, month=10, holiday=False, year=2012),
    "🚲 Weekend Leisure": dict(hour=14, weekday="Saturday", wx=1, temp=26, hum=50, wind=8, month=7, holiday=False, year=2012),
    "🔧 Night Maintenance": dict(hour=4, weekday="Thursday", wx=1, temp=12, hum=65, wind=6, month=5, holiday=False, year=2012),
}

THEMES = {
    "Day Mode": {
        "bg": "linear-gradient(135deg, #eaf5f5 0%, #f5f9fc 50%, #e7f4f3 100%)",
        "sidebar_bg": "#ffffff",
        "card_bg": "#ffffff",
        "card_alt": "#f3f7fa",
        "filter_input_bg": "#f3f7fa",
        "popover_bg": "#ffffff",
        "border": "#e1ecf2",
        "shadow": "0 4px 20px rgba(15, 35, 50, 0.04)",
        "text": "#0f172a",
        "muted": "#64748b",
        "accent": "#0d9488",
        "accent_dark": "#0f766e",
        "accent_soft": "#e1f4f1",
        "area_fill": "rgba(13, 148, 136, 0.14)",
        "indigo": "#6366f1",
        "indigo_soft": "#eef2ff",
        "sky": "#0284c7",
        "sky_soft": "#e0f2fe",
        "violet": "#7c3aed",
        "violet_soft": "#f3e8ff",
        "success": "#059669",
        "warn": "#d97706",
        "danger": "#ef4444",
        "danger_soft": "#fee2e2",
        "plotly_template": "plotly_white",
        "grid": "#e8eff5",
        "hover_bg": "#ffffff",
        "palette": ["#0d9488", "#6366f1", "#38bdf8", "#f59e0b", "#ef4444"],
        "heatmap": "Teal",
        "corr_scale": [[0.0, "#a5b4fc"], [0.5, "#f8fafc"], [1.0, "#5eead4"]],
    },
    "Night Mode": {
        "bg": "linear-gradient(135deg, #07101c 0%, #0b1626 55%, #091a24 100%)",
        "sidebar_bg": "#0d1726",
        "card_bg": "#111f33",
        "card_alt": "#182b45",
        "filter_input_bg": "#0D1726",
        "popover_bg": "#15253d",
        "border": "#223857",
        "shadow": "0 6px 24px rgba(0, 0, 0, 0.30)",
        "text": "#f1f5f9",
        "muted": "#9fb1c7",
        "accent": "#2dd4bf",
        "accent_dark": "#5eead4",
        "accent_soft": "rgba(45, 212, 191, 0.16)",
        "area_fill": "rgba(45, 212, 191, 0.16)",
        "indigo": "#818cf8",
        "indigo_soft": "rgba(129, 140, 248, 0.18)",
        "sky": "#38bdf8",
        "sky_soft": "rgba(56, 189, 248, 0.18)",
        "violet": "#a78bfa",
        "violet_soft": "rgba(167, 139, 250, 0.18)",
        "success": "#34d399",
        "warn": "#fbbf24",
        "danger": "#fb7185",
        "danger_soft": "rgba(251, 113, 133, 0.18)",
        "plotly_template": "plotly_dark",
        "grid": "#1e324d",
        "hover_bg": "#15253d",
        "palette": ["#2dd4bf", "#818cf8", "#38bdf8", "#fbbf24", "#fb7185"],
        "heatmap": "Teal",
        "corr_scale": [[0.0, "#4f46e5"], [0.5, "#182b45"], [1.0, "#0d9488"]],
    },
}

st.set_page_config(
    page_title="BikePulse · Bike-Sharing Operations",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CACHED DATA, MODEL & CANONICAL DIAGNOSTICS
# =========================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["date", "datetime"])


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def compute_model_diagnostics(_bikes: pd.DataFrame, _rf_model) -> dict:
    """Compute canonical time-split evaluation metrics, test-week curves, and error breakdown."""
    train = _bikes[_bikes["date"] < SPLIT_CUTOFF].copy()
    test = _bikes[_bikes["date"] >= SPLIT_CUTOFF].copy()
    y_train, y_test = train["cnt"], test["cnt"]

    def score(name: str, preds: np.ndarray) -> tuple[dict, np.ndarray]:
        clipped = np.clip(preds, 0, None)
        metrics = {
            "Model": name,
            "MAE": round(mean_absolute_error(y_test, clipped), 2),
            "RMSE": round(mean_squared_error(y_test, clipped) ** 0.5, 2),
            "R2": round(r2_score(y_test, clipped), 2),
        }
        return metrics, clipped

    usual = train.groupby(["hr", "workingday"])["cnt"].mean().rename("baseline_pred")
    base_raw = test.join(usual, on=["hr", "workingday"])["baseline_pred"].values
    base_metrics, base_pred = score("Baseline (hr × workingday avg)", base_raw)

    # Verified offline notebook benchmark (no regressor trained in dashboard)
    lin_metrics = {
        "Model": "Linear Regression (one-hot, notebook)",
        "MAE": 97.25,
        "RMSE": 132.31,
        "R2": 0.63,
    }

    rf_metrics, rf_pred = score("Random Forest (bike_model.joblib)", _rf_model.predict(test[FEATURE_ORDER]))

    # Verified offline notebook experimental benchmark (no regressor trained in dashboard)
    hgb_metrics = {
        "Model": "Exp: HistGradientBoosting (+cyc hr)",
        "MAE": 43.00,
        "RMSE": 66.12,
        "R2": 0.91,
    }

    base_mae = base_metrics["MAE"]
    hgb_gain = (1.0 - hgb_metrics["MAE"] / base_mae) * 100
    hgb_metrics["vs Baseline"] = f"{hgb_gain:+.1f}%"

    rows = []
    for row in [base_metrics, lin_metrics, rf_metrics]:
        if row["Model"].startswith("Baseline"):
            row["vs Baseline"] = "—"
        else:
            pct = (1.0 - row["MAE"] / base_mae) * 100
            row["vs Baseline"] = f"{pct:+.1f}%"
        rows.append(row)

    week_mask = test["datetime"].between("2012-10-01", "2012-10-08")
    week_df = pd.DataFrame({
        "datetime": test.loc[week_mask, "datetime"],
        "Actual": y_test[week_mask].values,
        "Random Forest": rf_pred[week_mask.values],
        "Baseline": base_pred[week_mask.values],
    })

    err_df = test.assign(
        Predicted=np.round(rf_pred, 1),
        Abs_Error=np.round(np.abs(y_test - rf_pred), 1),
    )
    err_by_weather = (
        err_df.groupby("weather")["Abs_Error"]
        .agg(Hours="count", Mean_MAE="mean", Median_AE="median")
        .round(1)
        .reset_index()
    )
    err_by_day_type = (
        err_df.groupby("day_type")["Abs_Error"]
        .agg(Hours="count", Mean_MAE="mean", Median_AE="median")
        .round(1)
        .reset_index()
    )
    top_errors = (
        err_df.sort_values("Abs_Error", ascending=False)[
            ["datetime", "day_name", "workingday", "holiday", "weather", "temp_c", "cnt", "Predicted", "Abs_Error"]
        ]
        .head(10)
        .copy()
    )
    top_errors["datetime"] = top_errors["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    top_errors["temp_c"] = top_errors["temp_c"].round(1)

    return {
        "train_n": len(train),
        "test_n": len(test),
        "comparison": rows,
        "hgb_metrics": hgb_metrics,
        "week_df": week_df,
        "err_by_weather": err_by_weather,
        "err_by_day_type": err_by_day_type,
        "top_errors": top_errors,
    }


# =========================================================
# FINEDGE-INSPIRED CSS & COMPONENT HELPERS
# =========================================================
def flat_html(raw: str) -> str:
    """Collapse indentation/newlines so Markdown never treats HTML blocks as code blocks."""
    return " ".join(raw.split())


def apply_theme_css(theme: dict) -> None:
    """Apply FinEdge-inspired styling, Day/Night parity, and override all default red widget accents."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {{
            --primary-color: {theme['accent']};
        }}
        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            accent-color: {theme['accent']};
        }}
        .stApp {{
            background: {theme['bg']};
            color: {theme['text']};
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stSidebar"] {{
            background-color: {theme['sidebar_bg']};
            border-right: 1px solid {theme['border']};
        }}
        [data-testid="stSidebar"] * {{
            color: {theme['text']};
        }}
        .block-container {{
            padding-top: 3.7rem;
            padding-bottom: 2.2rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 1440px;
        }}
        h1, h2, h3, h4, p, li, label, span {{
            color: {theme['text']};
        }}
        .stCaption, [data-testid="stCaptionContainer"] * {{
            color: {theme['muted']} !important;
            line-height: 1.4 !important;
        }}

        /* Sidebar brand & nav pills */
        .brand-row {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding: 0.25rem 0 0.9rem 0;
            margin-bottom: 0.4rem;
            border-bottom: 1px solid {theme['border']};
        }}
        .brand-logo {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, {theme['accent']} 0%, {theme['indigo']} 100%);
            color: #ffffff !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.1rem;
            font-weight: 700;
            box-shadow: 0 3px 10px rgba(13, 148, 136, 0.25);
        }}
        .brand-name {{
            font-size: 1.18rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {theme['text']};
            margin: 0;
            line-height: 1.2;
        }}
        .brand-sub {{
            font-size: 0.72rem;
            color: {theme['muted']};
            margin: 0;
        }}

        /* Radio buttons & checkboxes: version-proof selectors so selected dot/check is ALWAYS visible */
        [data-testid="stRadioOption"] {{
            border-radius: 10px !important;
            padding: 0.3rem 0.55rem !important;
            cursor: pointer !important;
        }}
        [data-testid="stRadio"] label {{
            cursor: pointer !important;
        }}
        /* Clear visible unselected ring in both Day & Night modes (never override the inner dot!) */
        [data-testid="stRadioOption"] > div > div:first-child {{
            border: 2px solid {theme['muted']} !important;
            background-color: transparent !important;
        }}
        /* Selected ring & inner dot across React-Aria / BaseWeb / native DOM variants */
        [data-selected="true"] [data-testid="stRadioOption"] > div > div:first-child,
        [data-selected] [data-testid="stRadioOption"] > div > div:first-child,
        [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child,
        [data-testid="stRadioOption"][aria-checked="true"] > div > div:first-child,
        [data-testid="stRadioOption"]:has(input:checked) > div > div:first-child,
        [data-testid="stRadio"] label:has(input:checked) > div:first-child {{
            background-color: {theme['accent']} !important;
            border-color: {theme['accent']} !important;
        }}
        [data-selected="true"] [data-testid="stRadioOption"] > div > div:first-child > div,
        [data-selected] [data-testid="stRadioOption"] > div > div:first-child > div,
        [data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div,
        [data-testid="stRadioOption"][aria-checked="true"] > div > div:first-child > div,
        [data-testid="stRadioOption"]:has(input:checked) > div > div:first-child > div {{
            background-color: #ffffff !important;
            opacity: 1 !important;
            transform: scale(1) !important;
        }}
        /* Sidebar active radio pill highlight */
        [data-testid="stSidebar"] [data-selected="true"] [data-testid="stRadioOption"],
        [data-testid="stSidebar"] [data-selected] [data-testid="stRadioOption"],
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked),
        [data-testid="stSidebar"] [data-testid="stRadioOption"][aria-checked="true"] {{
            background-color: {theme['accent_soft']} !important;
        }}
        [data-testid="stSidebar"] [data-selected="true"] [data-testid="stRadioOption"] p,
        [data-testid="stSidebar"] [data-selected] [data-testid="stRadioOption"] p,
        [data-testid="stSidebar"] [data-testid="stRadioOption"]:has(input:checked) p,
        [data-testid="stSidebar"] [data-testid="stRadioOption"][aria-checked="true"] p {{
            color: {theme['accent_dark']} !important;
            font-weight: 600 !important;
        }}
        /* Fallback native radio appearance (Streamlit variants using standard <input type="radio">) */
        [data-testid="stRadio"] input[type="radio"] {{
            accent-color: {theme['accent']} !important;
        }}
        [data-testid="stCheckbox"] label:has(input:checked) span[role="checkbox"],
        [data-testid="stCheckbox"] label:has(input:checked) > span:first-child {{
            background-color: {theme['accent']} !important;
            border-color: {theme['accent']} !important;
        }}

        /* Multiselect & Selectbox: exact Streamlit 1.68 stMultiSelect / stSelectbox selectors (#0D1726 in Night Mode) */
        [data-testid="stMultiSelect"] div:has(> [data-testid="stMultiSelectTagsContainer"]),
        [data-testid="stSelectbox"] div:has(> input) {{
            background-color: {theme['filter_input_bg']} !important;
            border-color: {theme['border']} !important;
            border-radius: 10px !important;
            color: {theme['text']} !important;
        }}
        [data-testid="stMultiSelectTagsContainer"],
        [data-testid="stMultiSelect"] input,
        [data-testid="stSelectbox"] input {{
            background-color: transparent !important;
            color: {theme['text']} !important;
        }}
        [data-testid="stMultiSelect"] span[data-tag] {{
            background-color: {theme['accent_soft']} !important;
            color: {theme['accent_dark']} !important;
            border: 1px solid {theme['accent']}55 !important;
            border-radius: 8px !important;
        }}
        [data-testid="stMultiSelect"] span[data-tag] span,
        [data-testid="stMultiSelect"] span[data-tag] button {{
            color: {theme['accent_dark']} !important;
        }}
        [data-testid="stMultiSelect"] svg,
        [data-testid="stSelectbox"] svg {{
            color: {theme['muted']} !important;
            fill: {theme['muted']} !important;
        }}
        [data-testid="stMultiSelect"] span[data-tag] svg {{
            color: {theme['accent_dark']} !important;
            fill: {theme['accent_dark']} !important;
        }}
        [data-testid="stMultiSelectDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] {{
            background-color: {theme['popover_bg']} !important;
            border: 1px solid {theme['border']} !important;
            color: {theme['text']} !important;
        }}
        [data-testid="stMultiSelectDropdown"] [role="option"],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"] {{
            background-color: transparent !important;
            color: {theme['text']} !important;
        }}
        [data-testid="stMultiSelectDropdown"] [role="option"]:hover,
        [data-testid="stMultiSelectDropdown"] [data-hovered] [data-item-hl],
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover {{
            background-color: {theme['accent_soft']} !important;
            color: {theme['accent_dark']} !important;
        }}

        /* Sliders in teal */
        div[data-testid="stSlider"] [role="slider"] {{
            background-color: {theme['accent']} !important;
            border-color: {theme['accent']} !important;
        }}
        div[data-testid="stSlider"] div[data-testid="stTickBar"] {{
            color: {theme['muted']} !important;
        }}

        /* Top Header Bar */
        .topbar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            margin-bottom: 1.1rem;
        }}
        .topbar-title {{
            font-size: 1.7rem;
            font-weight: 700;
            letter-spacing: -0.025em;
            line-height: 1.2;
            margin: 0;
            color: {theme['text']};
        }}
        .topbar-sub {{
            font-size: 0.88rem;
            color: {theme['muted']};
            margin: 0.25rem 0 0 0;
        }}
        .topbar-pills {{
            display: flex;
            align-items: center;
            gap: 0.6rem;
            flex-wrap: wrap;
        }}
        .pill-chip {{
            background: {theme['card_bg']};
            border: 1px solid {theme['border']};
            box-shadow: {theme['shadow']};
            border-radius: 999px;
            padding: 0.42rem 0.9rem;
            font-size: 0.8rem;
            font-weight: 500;
            color: {theme['text']};
            white-space: nowrap;
        }}
        .pill-chip strong {{
            color: {theme['accent']};
        }}

        /* FinEdge KPI Cards */
        .kpi-card {{
            background: {theme['card_bg']};
            border: 1px solid {theme['border']};
            border-radius: 16px;
            padding: 1rem 1.05rem;
            box-shadow: {theme['shadow']};
            display: flex;
            align-items: flex-start;
            gap: 0.85rem;
            min-height: 112px;
        }}
        .kpi-icon {{
            width: 40px;
            height: 40px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.15rem;
            flex-shrink: 0;
            margin-top: 0.1rem;
        }}
        .kpi-body {{
            min-width: 0;
            flex: 1;
        }}
        .kpi-label {{
            font-size: 0.8rem;
            font-weight: 500;
            color: {theme['muted']};
            margin: 0 0 0.22rem 0;
            line-height: 1.25;
        }}
        .kpi-value {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {theme['text']};
            margin: 0 0 0.28rem 0;
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1.3;
            margin: 0;
        }}

        /* Bordered Streamlit containers styled as FinEdge cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {theme['card_bg']};
            border: 1px solid {theme['border']} !important;
            border-radius: 16px !important;
            box-shadow: {theme['shadow']};
            padding: 0.35rem 0.45rem;
            overflow: hidden;
            min-width: 0;
        }}
        .card-head {{
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            margin-bottom: 0.2rem;
        }}
        .card-title {{
            font-size: 1rem;
            font-weight: 600;
            color: {theme['text']};
            margin: 0;
        }}
        .card-tag {{
            font-size: 0.74rem;
            font-weight: 600;
            padding: 0.18rem 0.6rem;
            border-radius: 999px;
            background: {theme['card_alt']};
            border: 1px solid {theme['border']};
            color: {theme['muted']};
            white-space: nowrap;
        }}
        .card-big-stat {{
            display: flex;
            align-items: baseline;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin: 0.1rem 0 0.35rem 0;
        }}
        .card-big-num {{
            font-size: 1.42rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {theme['text']};
        }}
        .card-big-delta {{
            font-size: 0.78rem;
            font-weight: 600;
            color: {theme['success']};
        }}

        /* Notable Days & Anomalies Feed */
        .feed-list {{
            display: flex;
            flex-direction: column;
            gap: 0.58rem;
            margin-top: 0.55rem;
        }}
        .feed-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.65rem;
            padding: 0.62rem 0.65rem;
            border-radius: 12px;
            background: {theme['card_alt']};
            border: 1px solid {theme['border']};
        }}
        .feed-left {{
            display: flex;
            align-items: center;
            gap: 0.62rem;
            min-width: 0;
        }}
        .feed-ico {{
            width: 34px;
            height: 34px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 0.95rem;
            flex-shrink: 0;
        }}
        .feed-title {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {theme['text']};
            margin: 0;
            line-height: 1.25;
        }}
        .feed-sub {{
            font-size: 0.72rem;
            color: {theme['muted']};
            margin: 0.1rem 0 0 0;
            line-height: 1.25;
        }}
        .feed-val {{
            font-size: 0.83rem;
            font-weight: 700;
            white-space: nowrap;
            text-align: right;
        }}

        /* Sidebar export card */
        .sidebar-promo {{
            background: {theme['card_alt']};
            border: 1px solid {theme['border']};
            border-radius: 14px;
            padding: 0.85rem;
            margin-top: 0.5rem;
            margin-bottom: 0.6rem;
        }}
        .sidebar-promo-title {{
            font-size: 0.86rem;
            font-weight: 700;
            color: {theme['text']};
            margin: 0 0 0.2rem 0;
        }}
        .sidebar-promo-sub {{
            font-size: 0.75rem;
            color: {theme['muted']};
            margin: 0;
            line-height: 1.35;
        }}

        /* Buttons */
        .stButton > button, .stDownloadButton > button {{
            background-color: {theme['card_alt']};
            color: {theme['text']};
            border: 1px solid {theme['border']};
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.83rem;
            min-height: 2.45rem;
            padding: 0.4rem 0.75rem;
            line-height: 1.25;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: {theme['accent']};
            color: {theme['accent']};
        }}
        [data-testid="stExpander"] {{
            background-color: {theme['card_alt']};
            border: 1px solid {theme['border']};
            border-radius: 12px;
        }}
        .status-chip {{
            display: inline-block;
            padding: 0.34rem 0.85rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
            margin: 0.35rem 0;
        }}
        .table-scroll {{
            width: 100%;
            max-width: 100%;
            overflow-x: auto;
            -webkit-overflow-scrolling: touch;
        }}
        .themed-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.83rem;
            margin: 0.45rem 0 0.65rem 0;
        }}
        .themed-table th {{
            text-align: left;
            padding: 0.52rem 0.6rem;
            background-color: {theme['card_alt']};
            color: {theme['muted']};
            border-bottom: 2px solid {theme['border']};
            font-weight: 600;
            white-space: nowrap;
        }}
        .themed-table td {{
            padding: 0.48rem 0.6rem;
            color: {theme['text']};
            border-bottom: 1px solid {theme['border']};
            line-height: 1.35;
            white-space: nowrap;
        }}
        .themed-table tr.highlight td {{
            background-color: {theme['accent_soft']};
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    col,
    icon: str,
    icon_bg: str,
    icon_color: str,
    label: str,
    value: str,
    delta: str,
    delta_color: str,
) -> None:
    html = flat_html(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon" style="background:{icon_bg};color:{icon_color};">{icon}</div>
            <div class="kpi-body">
                <p class="kpi-label">{label}</p>
                <p class="kpi-value">{value}</p>
                <p class="kpi-delta" style="color:{delta_color};">{delta}</p>
            </div>
        </div>
        """
    )
    col.markdown(html, unsafe_allow_html=True)


def style_figure(
    fig: go.Figure,
    theme: dict,
    height: int = 310,
    show_legend: bool = True,
    left_margin: int = 48,
    top_margin: int = 44,
) -> go.Figure:
    """Force full Day/Night contrast on axes, ticks, legends, colorbars, and hover tooltips."""
    fig.update_layout(
        template=theme["plotly_template"],
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=theme["text"], size=12),
        margin=dict(l=left_margin, r=16, t=top_margin, b=40),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            title_text="",
            font=dict(color=theme["text"], size=11.5),
            bgcolor="rgba(0,0,0,0)",
        ),
        hoverlabel=dict(
            bgcolor=theme["hover_bg"],
            bordercolor=theme["border"],
            font=dict(color=theme["text"], size=12),
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        tickfont=dict(color=theme["muted"], size=11),
        title_font=dict(color=theme["text"], size=12),
        zeroline=False,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=theme["grid"],
        linecolor=theme["border"],
        tickfont=dict(color=theme["muted"], size=11),
        title_font=dict(color=theme["text"], size=12),
        zeroline=False,
        automargin=True,
    )
    return fig


def render_html_table(df: pd.DataFrame, highlight_col: str = "", highlight_val: str = "") -> str:
    headers = "".join(f"<th>{col}</th>" for col in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        is_hl = highlight_col and str(row[highlight_col]) == highlight_val
        cls = ' class="highlight"' if is_hl else ""
        cells = "".join(f"<td>{row[col]}</td>" for col in df.columns)
        body_rows.append(f"<tr{cls}>{cells}</tr>")
    return f'<div class="table-scroll"><table class="themed-table"><thead><tr>{headers}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


# =========================================================
# CANONICAL SIMULATOR HELPERS
# =========================================================
def derive_workingday(weekday_name: str, is_holiday: bool) -> int:
    return 0 if (is_holiday or weekday_name in WEEKEND_DAYS) else 1


def build_feature_row(
    hour: int,
    working: int,
    holiday: int,
    weekday_num: int,
    month: int,
    yr_code: int,
    wx: int,
    temp_c: float,
    feels_like_c: float,
    humidity_pct: float,
    wind_speed: float,
    season_code: int | None = None,
) -> pd.DataFrame:
    return pd.DataFrame([{
        "hr": hour,
        "workingday": working,
        "holiday": holiday,
        "weekday": weekday_num,
        "mnth": month,
        "season": MONTH_TO_SEASON[month] if season_code is None else int(season_code),
        "yr": yr_code,
        "weathersit": wx,
        "temp_c": float(temp_c),
        "feels_like_c": float(feels_like_c),
        "humidity_pct": float(humidity_pct),
        "wind_speed": float(wind_speed),
    }])[FEATURE_ORDER]


def predict_24h_curve(model, params: dict) -> np.ndarray:
    rows = pd.concat([
        build_feature_row(
            hour=h,
            working=params["working"],
            holiday=params["holiday"],
            weekday_num=params["weekday_num"],
            month=params["month"],
            yr_code=params["yr_code"],
            wx=params["wx"],
            temp_c=params["temp_c"],
            feels_like_c=params["feels_like_c"],
            humidity_pct=params["humidity_pct"],
            wind_speed=params["wind_speed"],
            season_code=params.get("season_code"),
        )
        for h in range(24)
    ], ignore_index=True)
    return np.clip(model.predict(rows), 0, None)


def operational_guidance(rides: int, theme: dict) -> tuple[str, str, str]:
    if rides < 60:
        return "Quiet / Maintenance Window", theme["success"], "Safe to schedule fleet maintenance & dock repairs."
    if rides < 250:
        return "Moderate Demand", theme["accent"], "Standard station balancing; monitor transit hubs."
    if rides < 450:
        return "High Demand", theme["warn"], "Pre-position bikes at busy commuter & leisure docks."
    return "Peak Rush Demand", theme["danger"], "Deploy rebalancing trucks ahead of peak arrival."


def init_session_state() -> None:
    defaults = {
        "nav_page": NAV_ITEMS[0],
        "theme_mode": "Day Mode",
        "flt_years": [2011, 2012],
        "flt_seasons": SEASON_ORDER.copy(),
        "flt_day_type": "All days",
        "flt_weather": WEATHER_CHART_ORDER.copy(),
        "pred_hour": 8,
        "pred_weekday": "Wednesday",
        "pred_wx": 1,
        "pred_temp": 22,
        "pred_hum": 55,
        "pred_wind": 10,
        "pred_month": 6,
        "pred_holiday": False,
        "pred_year": 2012,
        "pinned_scenario": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(name: str) -> None:
    p = SCENARIO_PRESETS[name]
    st.session_state["pred_hour"] = p["hour"]
    st.session_state["pred_weekday"] = p["weekday"]
    st.session_state["pred_wx"] = p["wx"]
    st.session_state["pred_temp"] = p["temp"]
    st.session_state["pred_hum"] = p["hum"]
    st.session_state["pred_wind"] = p["wind"]
    st.session_state["pred_month"] = p["month"]
    st.session_state["pred_holiday"] = p["holiday"]
    st.session_state["pred_year"] = p["year"]


def reset_filters() -> None:
    st.session_state["flt_years"] = [2011, 2012]
    st.session_state["flt_seasons"] = SEASON_ORDER.copy()
    st.session_state["flt_day_type"] = "All days"
    st.session_state["flt_weather"] = WEATHER_CHART_ORDER.copy()


# =========================================================
# BOOTSTRAP & FINEDGE SIDEBAR
# =========================================================
bikes = load_data()
model = load_model()
diag = compute_model_diagnostics(bikes, model)
init_session_state()

theme_mode = st.session_state["theme_mode"]
theme = THEMES[theme_mode]

with st.sidebar:
    st.markdown(
        flat_html(
            """
            <div class="brand-row">
                <div class="brand-logo">🚲</div>
                <div>
                    <p class="brand-name">BikePulse</p>
                    <p class="brand-sub">Capital Bikeshare Ops</p>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    active_page = st.radio(
        "Navigation",
        NAV_ITEMS,
        key="nav_page",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("##### Appearance")
    theme_mode = st.radio(
        "Theme Mode",
        ["Day Mode", "Night Mode"],
        horizontal=True,
        key="theme_mode",
        label_visibility="collapsed",
    )
    theme = THEMES[theme_mode]

    st.divider()
    st.markdown("##### Scope Filters")
    years = st.multiselect("Year", [2011, 2012], key="flt_years")
    seasons = st.multiselect("Season", SEASON_ORDER, key="flt_seasons")
    day_type_filter = st.radio(
        "Day Type",
        ["All days", "Working day", "Weekend / holiday"],
        key="flt_day_type",
    )
    weather_filter = st.multiselect("Weather", WEATHER_CHART_ORDER, key="flt_weather")
    st.button("Reset Filters", on_click=reset_filters, width="stretch")

apply_theme_css(theme)

view = bikes[
    bikes["year"].isin(years)
    & bikes["season_name"].isin(seasons)
    & bikes["weather"].isin(weather_filter)
]
if day_type_filter != "All days":
    view = view[view["day_type"] == day_type_filter]

with st.sidebar:
    st.markdown(
        flat_html(
            """
            <div class="sidebar-promo">
                <p class="sidebar-promo-title">📄 Executive Report &amp; Data</p>
                <p class="sidebar-promo-sub">Download the executive PDF findings report or your filtered CSV slice.</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    if REPORT_PATH.exists():
        st.download_button(
            "Download report.pdf",
            data=REPORT_PATH.read_bytes(),
            file_name="bike_sharing_demand_report.pdf",
            mime="application/pdf",
            width="stretch",
        )
    if not view.empty:
        st.download_button(
            "Download Filtered CSV",
            data=view.to_csv(index=False).encode("utf-8"),
            file_name="bikes_filtered.csv",
            mime="text/csv",
            width="stretch",
        )
    missing_hrs = EXPECTED_HOURS_2YRS - len(bikes)
    st.caption(f"UCI ID 275 · {len(bikes):,}/{EXPECTED_HOURS_2YRS:,} hrs ({missing_hrs} outage hrs absent)")

# =========================================================
# TOP HEADER BAR
# =========================================================
page_titles = {
    NAV_ITEMS[0]: ("Overview", "Welcome back! Here's what's happening with bike-sharing demand across 2011–2012."),
    NAV_ITEMS[1]: ("Demand Predictor", "Simulate hourly demand by calendar & weather, and compare scenarios side by side."),
    NAV_ITEMS[2]: ("Model & Insights", "Canonical time-split evaluation, error diagnostics, and operational recommendations."),
}
hdr_title, hdr_sub = page_titles[active_page]
date_range_str = (
    f"{view['date'].min().strftime('%b %d, %Y')} – {view['date'].max().strftime('%b %d, %Y')}"
    if not view.empty
    else "No dates selected"
)
mode_badge = "☀️ Day" if theme_mode == "Day Mode" else "🌙 Night"

st.markdown(
    flat_html(
        f"""
        <div class="topbar">
            <div>
                <p class="topbar-title">{hdr_title}</p>
                <p class="topbar-sub">{hdr_sub}</p>
            </div>
            <div class="topbar-pills">
                <span class="pill-chip">📅 {date_range_str}</span>
                <span class="pill-chip">⏱️ <strong>{len(view):,}</strong> hrs · {view['date'].nunique() if not view.empty else 0:,} days</span>
                <span class="pill-chip">{mode_badge}</span>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

# =========================================================
# VIEW 1: OVERVIEW (Balanced FinEdge Grid, Zero Blank Space)
# =========================================================
if active_page == NAV_ITEMS[0]:
    if view.empty:
        st.warning("No records match your current sidebar filters. Click **Reset Filters** in the sidebar to restore data.")
    else:
        daily = view.groupby("date").agg(
            cnt=("cnt", "sum"),
            casual=("casual", "sum"),
            registered=("registered", "sum"),
        )
        total_rides = int(view["cnt"].sum())
        avg_daily = daily["cnt"].mean()
        peak_day = daily["cnt"].idxmax()
        peak_daily = int(daily.loc[peak_day, "cnt"])
        casual_pct = view["casual"].sum() / total_rides
        hourly_avg = view.groupby("hr")["cnt"].mean()
        busiest_hr = int(hourly_avg.idxmax())
        quietest_hr = int(hourly_avg.idxmin())

        yoy_delta_str = f"{len(view):,} recorded hrs"
        yoy_color = theme["success"]
        if {2011, 2012}.issubset(set(view["year"].unique())):
            ys = view.groupby("year")["cnt"].sum()
            yoy_pct = (ys[2012] / ys[2011] - 1) * 100
            yoy_delta_str = f"↑ +{yoy_pct:.1f}% vs 2011"
            yoy_color = theme["success"] if yoy_pct >= 0 else theme["danger"]

        # Row 1: 4 FinEdge KPI Cards
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        render_kpi_card(
            k1, "🚲", theme["accent_soft"], theme["accent"],
            "Total Rides", f"{total_rides:,}", yoy_delta_str, yoy_color,
        )
        render_kpi_card(
            k2, "📅", theme["sky_soft"], theme["sky"],
            "Avg Rides / Day", f"{avg_daily:,.0f}", f"Peak: {peak_daily:,} ({peak_day.strftime('%b %d, %Y')})", theme["accent"],
        )
        render_kpi_card(
            k3, "👥", theme["violet_soft"], theme["violet"],
            "Casual Rider Share", f"{casual_pct:.1%}", f"Registered: {1 - casual_pct:.1%}", theme["indigo"],
        )
        render_kpi_card(
            k4, "⏰", theme["indigo_soft"], theme["indigo"],
            "Busiest Hour", f"{busiest_hr:02d}:00", f"{hourly_avg.max():.0f}/hr avg · Quietest {quietest_hr:02d}:00", theme["success"],
        )

        st.markdown("")
        # Row 2: 3-Column Balanced Grid (all 3 cards aligned to ~395px height)
        r2_left, r2_mid, r2_right = st.columns([1.45, 1.0, 1.05], gap="medium")

        with r2_left:
            with st.container(border=True):
                st.markdown(
                    flat_html(
                        f"""
                        <div class="card-head">
                            <p class="card-title">Demand Overview</p>
                            <span class="card-tag">Hourly &amp; Daily Profile</span>
                        </div>
                        <div class="card-big-stat">
                            <span class="card-big-num">{hourly_avg.max():.0f} rides/hr</span>
                            <span class="card-big-delta">Peak {busiest_hr:02d}:00 · Quietest {hourly_avg.min():.0f}/hr ({quietest_hr:02d}:00)</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                overview_mode = st.radio(
                    "Overview chart mode",
                    ["Hourly by Day Type", "Casual vs. Registered", "Daily 7-Day Trend"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                if overview_mode == "Hourly by Day Type":
                    hdf = view.groupby(["hr", "day_type"])["cnt"].mean().reset_index()
                    fig_main = go.Figure()
                    for idx, dt_name in enumerate(["Working day", "Weekend / holiday"]):
                        sub = hdf[hdf["day_type"] == dt_name]
                        if sub.empty:
                            continue
                        col_hex = theme["palette"][idx]
                        fig_main.add_trace(
                            go.Scatter(
                                x=sub["hr"],
                                y=sub["cnt"],
                                name=dt_name,
                                mode="lines",
                                line=dict(color=col_hex, width=2.8, shape="spline"),
                                fill="tozeroy" if idx == 0 else None,
                                fillcolor=theme["area_fill"] if idx == 0 else None,
                            )
                        )
                    fig_main.update_xaxes(title="Hour of Day", dtick=3)
                    fig_main.update_yaxes(title="Avg Rides / Hour")
                elif overview_mode == "Casual vs. Registered":
                    rdf = view.groupby("hr")[["registered", "casual"]].mean().reset_index()
                    fig_main = go.Figure()
                    fig_main.add_trace(
                        go.Scatter(
                            x=rdf["hr"], y=rdf["registered"], name="Registered",
                            mode="lines", line=dict(color=theme["palette"][0], width=2.8, shape="spline"),
                            fill="tozeroy", fillcolor=theme["area_fill"],
                        )
                    )
                    fig_main.add_trace(
                        go.Scatter(
                            x=rdf["hr"], y=rdf["casual"], name="Casual",
                            mode="lines", line=dict(color=theme["palette"][1], width=2.6, shape="spline"),
                        )
                    )
                    fig_main.update_xaxes(title="Hour of Day", dtick=3)
                    fig_main.update_yaxes(title="Avg Rides / Hour")
                else:
                    tdf = daily.reset_index().sort_values("date")
                    tdf["7-Day Avg"] = tdf["cnt"].rolling(7, min_periods=1).mean()
                    fig_main = go.Figure()
                    fig_main.add_trace(
                        go.Scatter(
                            x=tdf["date"], y=tdf["cnt"], name="Daily rides",
                            mode="lines", line=dict(color=theme["palette"][1], width=1), opacity=0.35,
                        )
                    )
                    fig_main.add_trace(
                        go.Scatter(
                            x=tdf["date"], y=tdf["7-Day Avg"], name="7-day rolling avg",
                            mode="lines", line=dict(color=theme["palette"][0], width=2.6, shape="spline"),
                            fill="tozeroy", fillcolor=theme["area_fill"],
                        )
                    )
                    fig_main.update_xaxes(title="Date")
                    fig_main.update_yaxes(title="Rides / Day")
                st.plotly_chart(style_figure(fig_main, theme, height=275, show_legend=True, top_margin=34), width="stretch", theme=None)

        with r2_mid:
            with st.container(border=True):
                st.markdown(
                    flat_html(
                        """
                        <div class="card-head">
                            <p class="card-title">Rides by Category</p>
                            <span class="card-tag">Share Breakdown</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                donut_mode = st.radio(
                    "Donut mode",
                    ["Season", "Rider Type"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                if donut_mode == "Season":
                    sdf = view.groupby("season_name")["cnt"].sum().reindex(SEASON_ORDER).dropna().reset_index()
                    labels, values = sdf["season_name"], sdf["cnt"]
                else:
                    labels = ["Registered", "Casual"]
                    values = [int(view["registered"].sum()), int(view["casual"].sum())]

                fig_donut = go.Figure(
                    data=[
                        go.Pie(
                            labels=labels,
                            values=values,
                            hole=0.64,
                            domain=dict(x=[0.0, 1.0], y=[0.20, 0.98]),
                            marker=dict(colors=theme["palette"]),
                            textinfo="percent",
                            textfont=dict(color="#ffffff", size=11.5),
                            hovertemplate="%{label}: %{value:,} rides (%{percent})<extra></extra>",
                        )
                    ]
                )
                total_label = f"{total_rides / 1e6:.2f}M" if total_rides >= 1_000_000 else f"{total_rides:,}"
                fig_donut.add_annotation(
                    text=f"<b>{total_label}</b><br><span style='font-size:11px;color:{theme['muted']}'>Total Rides</span>",
                    x=0.5, y=0.59, font_size=15, showarrow=False,
                    font=dict(color=theme["text"]),
                )
                fig_donut = style_figure(fig_donut, theme, height=325, show_legend=True, left_margin=10, top_margin=8)
                fig_donut.update_layout(
                    legend=dict(
                        orientation="h",
                        y=0.02,
                        yanchor="bottom",
                        x=0.5,
                        xanchor="center",
                        font=dict(color=theme["text"], size=11.5),
                    ),
                    margin=dict(l=10, r=10, t=8, b=10),
                    hovermode="closest",
                )
                st.plotly_chart(fig_donut, width="stretch", theme=None)

        with r2_right:
            with st.container(border=True):
                st.markdown(
                    flat_html(
                        """
                        <div class="card-head">
                            <p class="card-title">Notable Days &amp; Anomalies</p>
                            <span class="card-tag">Extremes</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                quiet_day = daily["cnt"].idxmin()
                quiet_cnt = int(daily.loc[quiet_day, "cnt"])
                top_err_row = diag["top_errors"].iloc[0]
                feed_items = [
                    ("🏆", theme["accent_soft"], theme["accent"], f"Peak Day ({peak_day.strftime('%b %d, %Y')})", "Highest volume in scope", f"+{peak_daily:,}", theme["success"]),
                    ("⛈️", theme["danger_soft"], theme["danger"], f"Quietest ({quiet_day.strftime('%b %d, %Y')})", "Severe storm / lowest rides", f"{quiet_cnt:,}", theme["danger"]),
                    ("🎄", theme["indigo_soft"], theme["indigo"], f"Top Miss ({top_err_row['datetime'][:10]})", "Bridge day / holiday edge", f"±{top_err_row['Abs_Error']:.0f}", theme["warn"]),
                    ("📉", theme["sky_soft"], theme["sky"], "Missing Outage Hours", "2011–2012 system log audit", f"{missing_hrs} hrs", theme["muted"]),
                ]
                rows_html = "".join(
                    flat_html(
                        f"""
                        <div class="feed-row">
                            <div class="feed-left">
                                <div class="feed-ico" style="background:{bg};color:{fg};">{ico}</div>
                                <div>
                                    <p class="feed-title">{ttl}</p>
                                    <p class="feed-sub">{sub}</p>
                                </div>
                            </div>
                            <div class="feed-val" style="color:{vc};">{val}</div>
                        </div>
                        """
                    )
                    for ico, bg, fg, ttl, sub, val, vc in feed_items
                )
                st.markdown(f'<div class="feed-list">{rows_html}</div>', unsafe_allow_html=True)

        st.markdown("")
        # Row 3: 2-Column Balanced Bottom Grid (exact matching heights)
        r3_left, r3_right = st.columns([1.0, 1.35], gap="medium")

        with r3_left:
            with st.container(border=True):
                st.markdown(
                    flat_html(
                        """
                        <div class="card-head">
                            <p class="card-title">Weather &amp; Temperature</p>
                            <span class="card-tag">Environment</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                env_mode = st.radio(
                    "Env mode",
                    ["By Weather", "By Temp (°C)"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                if env_mode == "By Weather":
                    wx_df = (
                        view.groupby("weather")
                        .agg(avg_rides=("cnt", "mean"), hours=("cnt", "size"))
                        .reindex(WEATHER_CHART_ORDER)
                        .dropna()
                        .reset_index()
                    )
                    wx_df["label"] = wx_df.apply(lambda r: f"{int(round(r['avg_rides']))} (n={int(r['hours']):,})", axis=1)
                    fig_env = px.bar(
                        wx_df,
                        x="weather",
                        y="avg_rides",
                        text="label",
                        hover_data={"hours": ":,", "avg_rides": ":.1f"},
                        color_discrete_sequence=[theme["palette"][0]],
                        labels={"weather": "", "avg_rides": "Avg Rides / Hr"},
                    )
                    fig_env.update_traces(
                        textposition="outside",
                        textfont=dict(color=theme["text"], size=11),
                        marker_cornerradius=6,
                    )
                    fig_env.update_yaxes(range=[0, max(10, wx_df["avg_rides"].max() * 1.24)])
                    st.plotly_chart(style_figure(fig_env, theme, height=295, show_legend=False, top_margin=24), width="stretch", theme=None)
                else:
                    tband = (
                        view.assign(temp_band=(view["temp_c"] // 2) * 2)
                        .groupby("temp_band")
                        .agg(avg_rides=("cnt", "mean"), hours=("cnt", "size"))
                        .reset_index()
                    )
                    fig_env = px.line(
                        tband, x="temp_band", y="avg_rides", markers=True,
                        hover_data={"hours": ":,"},
                        color_discrete_sequence=[theme["palette"][0]],
                        labels={"temp_band": "Temperature (°C)", "avg_rides": "Avg Rides / Hr"},
                    )
                    fig_env.update_traces(line=dict(width=2.6, shape="spline"))
                    st.plotly_chart(style_figure(fig_env, theme, height=295, show_legend=False, top_margin=24), width="stretch", theme=None)

        with r3_right:
            with st.container(border=True):
                st.markdown(
                    flat_html(
                        """
                        <div class="card-head">
                            <p class="card-title">Monthly Flow, Rhythm &amp; Correlations</p>
                            <span class="card-tag">Patterns</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )
                bottom_mode = st.radio(
                    "Bottom right mode",
                    ["Monthly 2011 vs. 2012", "Weekday × Hour Heatmap", "Pearson Correlation"],
                    horizontal=True,
                    label_visibility="collapsed",
                )
                if bottom_mode == "Monthly 2011 vs. 2012":
                    mdf = view.groupby(["year", "mnth"])["cnt"].sum().reset_index()
                    mdf["Year"] = mdf["year"].astype(str)
                    mdf["Month"] = mdf["mnth"].map(MONTH_NAMES)
                    fig_m = px.bar(
                        mdf,
                        x="Month",
                        y="cnt",
                        color="Year",
                        barmode="group",
                        category_orders={"Month": [MONTH_NAMES[m] for m in range(1, 13)]},
                        color_discrete_sequence=[theme["palette"][1], theme["palette"][0]],
                        labels={"cnt": "Total Rides", "Month": ""},
                    )
                    fig_m.update_traces(marker_cornerradius=5)
                    st.plotly_chart(style_figure(fig_m, theme, height=295, show_legend=True, top_margin=34), width="stretch", theme=None)
                elif bottom_mode == "Weekday × Hour Heatmap":
                    pivot = (
                        view.pivot_table(index="day_name", columns="hr", values="cnt", aggfunc="mean")
                        .reindex(DAY_ORDER)
                        .dropna(how="all")
                    )
                    fig_heat = px.imshow(
                        pivot,
                        aspect="auto",
                        color_continuous_scale=theme["heatmap"],
                        labels=dict(x="Hour of Day", y="Day", color="Rides"),
                    )
                    fig_heat = style_figure(fig_heat, theme, height=295, show_legend=False, left_margin=82, top_margin=24)
                    fig_heat.update_layout(
                        hovermode="closest",
                        coloraxis_colorbar=dict(
                            tickfont=dict(color=theme["muted"], size=11),
                            title=dict(font=dict(color=theme["text"], size=11.5)),
                        ),
                    )
                    st.plotly_chart(fig_heat, width="stretch", theme=None)
                else:
                    corr_cols = ["cnt", "temp_c", "feels_like_c", "humidity_pct", "wind_speed", "hr"]
                    corr_df = view[corr_cols].corr().round(2)
                    fig_corr = px.imshow(
                        corr_df,
                        text_auto=".2f",
                        zmin=-1,
                        zmax=1,
                        aspect="auto",
                        color_continuous_scale=theme["corr_scale"],
                        labels=dict(x="", y="", color="r"),
                    )
                    fig_corr.update_traces(textfont=dict(color=theme["text"], size=11.5))
                    fig_corr = style_figure(fig_corr, theme, height=270, show_legend=False, left_margin=95, top_margin=16)
                    fig_corr.update_layout(
                        hovermode="closest",
                        coloraxis_colorbar=dict(
                            tickfont=dict(color=theme["muted"], size=11),
                            title=dict(font=dict(color=theme["text"], size=11.5)),
                        ),
                    )
                    fig_corr.update_xaxes(side="bottom")
                    st.plotly_chart(fig_corr, width="stretch", theme=None)
                    st.caption("Linear Pearson correlation only; hour (hr) has a non-linear bimodal effect on cnt.")

# =========================================================
# VIEW 2: DEMAND PREDICTOR (SIMULATOR + A/B PINNING)
# =========================================================
elif active_page == NAV_ITEMS[1]:
    st.markdown("**Quick Scenarios** — load a realistic operational test case in one click:")
    p_cols = st.columns(len(SCENARIO_PRESETS), gap="small")
    for col, preset_name in zip(p_cols, SCENARIO_PRESETS):
        col.button(preset_name, on_click=apply_preset, args=(preset_name,), width="stretch")

    st.markdown("")
    with st.container(border=True):
        st.markdown(
            flat_html(
                """
                <div class="card-head">
                    <p class="card-title">Core Scenario Controls</p>
                    <span class="card-tag">Zero-Leakage Inputs</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        e1, e2, e3, e4 = st.columns(4, gap="medium")
        hour = e1.slider("Hour of Day", 0, 23, key="pred_hour", format="%02d:00")
        weekday_name = e2.selectbox("Day of Week", DAY_ORDER, key="pred_weekday")
        wx_code = e3.selectbox(
            "Weather Situation",
            options=list(WEATHER_OPTIONS.keys()),
            format_func=lambda k: WEATHER_OPTIONS[k],
            key="pred_wx",
        )
        temp_in = e4.slider("Temperature (°C)", -7, 39, key="pred_temp")

        f1, f2 = st.columns([1, 2], gap="medium")
        is_holiday = f1.checkbox("Public Holiday", key="pred_holiday")
        working_flag = derive_workingday(weekday_name, is_holiday)
        derived_label = "Working day (commuter profile)" if working_flag == 1 else "Weekend / holiday (leisure profile)"
        f2.markdown(
            flat_html(
                f'<span class="status-chip" style="background:{theme["accent_soft"]};color:{theme["accent"]};'
                f'border:1px solid {theme["border"]};">Auto-derived calendar type: {derived_label}</span>'
            ),
            unsafe_allow_html=True,
        )

        with st.expander("Fine-tune Weather & Calendar Defaults (Month, Season, Humidity, Wind, Year, Feels-like)"):
            ft1, ft2, ft3, ft4 = st.columns(4, gap="medium")
            month = ft1.slider("Month", 1, 12, key="pred_month")
            hum_in = ft2.slider("Humidity (%)", 0, 100, key="pred_hum")
            wind_in = ft3.slider("Wind Speed (0–67 scale)", 0, 57, key="pred_wind")
            year_choice = ft4.selectbox("Demand Year Scale", [2012, 2011], key="pred_year")
            ov1, ov2 = st.columns(2, gap="medium")
            custom_feels = ov1.checkbox("Override feels-like temperature (default = actual temp)", value=False)
            feels_in = (
                ov1.slider("Feels-like Temperature (°C)", -16, 50, int(temp_in))
                if custom_feels
                else temp_in
            )
            default_season_idx = MONTH_TO_SEASON[month] - 1
            custom_season = ov2.checkbox("Override astronomical season (default = month rule)", value=False)
            season_code = (
                SEASON_ORDER.index(ov2.selectbox("Season", SEASON_ORDER, index=default_season_idx)) + 1
                if custom_season
                else MONTH_TO_SEASON[month]
            )
            st.caption(
                "Note: UCI `hour.csv` switches seasons on equinox/solstice dates (Mar 21, Jun 21, Sep 23, Dec 21). "
                "The month rule is a convenient approximation; toggle **Override astronomical season** for exact transition dates. "
                "Defaults: `yr=2012`, `feels_like_c=temp`, `wind_speed=10`."
            )

    current_params = {
        "hour": hour,
        "working": working_flag,
        "holiday": int(is_holiday),
        "weekday_num": WEEKDAY_MAP[weekday_name],
        "month": month,
        "season_code": season_code,
        "yr_code": 1 if year_choice == 2012 else 0,
        "wx": wx_code,
        "temp_c": temp_in,
        "feels_like_c": feels_in,
        "humidity_pct": hum_in,
        "wind_speed": wind_in,
        "label": f"{weekday_name[:3]} · {WEATHER_OPTIONS[wx_code].split('/')[0].strip()} · {temp_in}°C",
    }

    preds_24 = predict_24h_curve(model, current_params)
    pred_rides = int(round(preds_24[hour]))
    tier_label, tier_color, tier_action = operational_guidance(pred_rides, theme)

    hist_subset = bikes[(bikes["hr"] == hour) & (bikes["workingday"] == working_flag)]
    hist_avg = hist_subset["cnt"].mean() if not hist_subset.empty else 0.0
    delta_hist = pred_rides - hist_avg

    with st.container(border=True):
        hdr_l, hdr_r1, hdr_r2 = st.columns([2.2, 1.0, 0.7], gap="small")
        hdr_l.markdown('<p class="card-title" style="padding-top:0.4rem;">Forecast Output &amp; 24-Hour Operational Window</p>', unsafe_allow_html=True)
        if hdr_r1.button("📌 Pin Current as Baseline (A)", width="stretch"):
            st.session_state["pinned_scenario"] = {
                "label": current_params["label"],
                "curve": preds_24.tolist(),
                "selected_hr_val": pred_rides,
            }
        if hdr_r2.button("Clear Pin", width="stretch", disabled=st.session_state["pinned_scenario"] is None):
            st.session_state["pinned_scenario"] = None

        wx_rows = pd.concat([
            build_feature_row(
                hour=hour,
                working=working_flag,
                holiday=int(is_holiday),
                weekday_num=WEEKDAY_MAP[weekday_name],
                month=month,
                yr_code=current_params["yr_code"],
                wx=w_code,
                temp_c=temp_in,
                feels_like_c=feels_in,
                humidity_pct=hum_in,
                wind_speed=wind_in,
                season_code=season_code,
            )
            for w_code in [1, 2, 3]
        ], ignore_index=True)
        wx_preds = np.clip(model.predict(wx_rows), 0, None)

        # Custom FinEdge KPI Cards (replaces st.metric to eliminate white-on-white delta pill issue in Night Mode)
        out_k1, out_k2, out_k3, out_k4 = st.columns(4, gap="medium")
        render_kpi_card(
            out_k1, "🎯", theme["accent_soft"], theme["accent"],
            "Predicted Rides", f"{pred_rides:,} / hr",
            f"{delta_hist:+.0f} vs hist slot avg",
            theme["success"] if delta_hist >= 0 else theme["warn"],
        )
        render_kpi_card(
            out_k2, "📊", theme["sky_soft"], theme["sky"],
            "Historical Slot Avg", f"{hist_avg:,.0f} / hr",
            f"{'Working' if working_flag else 'Off-day'} {hour:02d}:00",
            theme["muted"],
        )
        render_kpi_card(
            out_k3, "🍂", theme["violet_soft"], theme["violet"],
            "Active Season", SEASON_ORDER[season_code - 1],
            f"{MONTH_NAMES[month]} ({year_choice} scale)",
            theme["indigo"],
        )
        render_kpi_card(
            out_k4, "🌧️", theme["indigo_soft"], theme["indigo"],
            "Rain Impact (vs Clear)", f"{wx_preds[2]:,.0f} / hr",
            f"Clear: {wx_preds[0]:,.0f} · Mist: {wx_preds[1]:,.0f}",
            theme["warn"],
        )

        if wx_code == 4:
            st.warning(
                "Only **3 hours** of *Heavy Rain / Storm* exist in the 2011–2012 training data — "
                "treat this forecast as highly uncertain."
            )

        st.markdown(
            flat_html(
                f'<span class="status-chip" style="background:{tier_color}22;color:{tier_color};'
                f'border:1px solid {tier_color}66;">{tier_label} — {tier_action}</span>'
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            "Estimates only: Predictions are generated from historical 2011–2012 Capital Bikeshare (Washington, D.C.) data "
            "and are **not guaranteed future demand**."
        )

        fig_24 = go.Figure()
        y_ceiling = max(550, float(preds_24.max()) * 1.15)
        if st.session_state["pinned_scenario"] is not None:
            y_ceiling = max(y_ceiling, max(st.session_state["pinned_scenario"]["curve"]) * 1.15)

        fig_24.add_hrect(
            y0=0, y1=60,
            fillcolor=theme["success"], opacity=0.10, line_width=0,
            annotation_text="Maintenance Zone (<60/hr)", annotation_position="bottom right",
            annotation_font=dict(size=10.5, color=theme["success"]),
        )
        fig_24.add_hrect(
            y0=450, y1=y_ceiling,
            fillcolor=theme["danger"], opacity=0.09, line_width=0,
            annotation_text="Peak Rush Zone (450+/hr)", annotation_position="top right",
            annotation_font=dict(size=10.5, color=theme["danger"]),
        )

        if st.session_state["pinned_scenario"] is not None:
            pinned = st.session_state["pinned_scenario"]
            diff_val = pred_rides - pinned["selected_hr_val"]
            fig_24.add_trace(
                go.Scatter(
                    x=list(range(24)),
                    y=pinned["curve"],
                    mode="lines",
                    name=f"Pinned A: {pinned['label']}",
                    line=dict(color=theme["muted"], width=2, dash="dash"),
                )
            )
            st.caption(
                f"Comparison vs Pinned Scenario A at {hour:02d}:00: "
                f"**{diff_val:+d} rides/hr** (A = {pinned['selected_hr_val']:,}, B = {pred_rides:,})"
            )

        fig_24.add_trace(
            go.Scatter(
                x=list(range(24)),
                y=preds_24,
                mode="lines+markers",
                name=f"Current B: {current_params['label']}",
                line=dict(color=theme["palette"][0], width=2.8, shape="spline"),
                fill="tozeroy",
                fillcolor=theme["area_fill"],
                marker=dict(size=5),
            )
        )
        fig_24.add_trace(
            go.Scatter(
                x=[hour],
                y=[pred_rides],
                mode="markers",
                name=f"Selected ({hour:02d}:00)",
                marker=dict(color=theme["palette"][3], size=13, line=dict(width=2, color=theme["text"])),
            )
        )
        fig_24.update_xaxes(title="Hour of Day", dtick=2)
        fig_24.update_yaxes(title="Predicted Rides / Hour", range=[0, y_ceiling])
        st.plotly_chart(style_figure(fig_24, theme, height=330, show_legend=True, top_margin=38), width="stretch", theme=None)

# =========================================================
# VIEW 3: MODEL & INSIGHTS (Questions 6–8, Dynamically Computed)
# =========================================================
else:
    m_left, m_right = st.columns([1.15, 1.0], gap="medium")

    with m_left:
        with st.container(border=True):
            st.markdown(
                flat_html(
                    """
                    <div class="card-head">
                        <p class="card-title">Canonical Time-Split Evaluation</p>
                        <span class="card-tag">Sep–Dec 2012 Test</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            st.caption(
                f"Train: 2011-01-01 to 2012-08-31 ({diag['train_n']:,} hrs) · "
                f"Test: 2012-09-01 to 2012-12-31 ({diag['test_n']:,} hrs) · Zero leakage inputs."
            )
            comp_df = pd.DataFrame(diag["comparison"])
            st.markdown(
                render_html_table(comp_df, highlight_col="Model", highlight_val="Random Forest (bike_model.joblib)"),
                unsafe_allow_html=True,
            )
            hgb_m = diag["hgb_metrics"]
            st.caption(
                f"Dashboard loads only the saved `bike_model.joblib` (no regressors are trained at runtime). "
                f"Offline notebook benchmarks on the same split — Linear Regression: MAE 97.25; "
                f"experimental HistGradientBoosting (+ cyclical hr): MAE {hgb_m['MAE']:.2f}, RMSE {hgb_m['RMSE']:.2f}, R² {hgb_m['R2']:.2f} ({hgb_m['vs Baseline']} vs baseline)."
            )

    with m_right:
        with st.container(border=True):
            st.markdown(
                flat_html(
                    """
                    <div class="card-head">
                        <p class="card-title">Random Forest Feature Importance</p>
                        <span class="card-tag">12 Inputs</span>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )
            imp_df = (
                pd.DataFrame({"Feature": FEATURE_ORDER, "Importance": model.feature_importances_})
                .sort_values("Importance", ascending=True)
            )
            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=[theme["palette"][0]],
            )
            fig_imp.update_traces(marker_cornerradius=5)
            st.plotly_chart(style_figure(fig_imp, theme, height=320, show_legend=False, left_margin=92, top_margin=16), width="stretch", theme=None)

    st.markdown("")
    with st.container(border=True):
        st.markdown(
            flat_html(
                """
                <div class="card-head">
                    <p class="card-title">Test Week Validation (Oct 1–7, 2012)</p>
                    <span class="card-tag">Actual vs Predicted</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        w_df = diag["week_df"]
        fig_week = go.Figure()
        fig_week.add_trace(go.Scatter(x=w_df["datetime"], y=w_df["Actual"], name="Actual", line=dict(color=theme["text"], width=2)))
        fig_week.add_trace(go.Scatter(x=w_df["datetime"], y=w_df["Random Forest"], name="Random Forest", line=dict(color=theme["palette"][0], width=2.2, dash="dash")))
        fig_week.add_trace(go.Scatter(x=w_df["datetime"], y=w_df["Baseline"], name="Baseline", line=dict(color=theme["palette"][3], width=1.4), opacity=0.75))
        fig_week.update_xaxes(title="Date")
        fig_week.update_yaxes(title="Rides / Hour")
        st.plotly_chart(style_figure(fig_week, theme, height=300, show_legend=True, top_margin=34), width="stretch", theme=None)

    st.markdown("")
    with st.container(border=True):
        st.markdown(
            flat_html(
                """
                <div class="card-head">
                    <p class="card-title">Interactive Error Explorer (Test Period)</p>
                    <span class="card-tag">Error Diagnostics</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        err_view_mode = st.radio(
            "Inspect errors by",
            ["By Weather", "By Day Type", "Top 10 Worst Hours"],
            horizontal=True,
            label_visibility="collapsed",
        )
        if err_view_mode == "By Weather":
            st.markdown(render_html_table(diag["err_by_weather"]), unsafe_allow_html=True)
        elif err_view_mode == "By Day Type":
            st.markdown(render_html_table(diag["err_by_day_type"]), unsafe_allow_html=True)
        else:
            st.markdown(render_html_table(diag["top_errors"]), unsafe_allow_html=True)

    st.markdown("")
    with st.container(border=True):
        st.markdown(
            flat_html(
                """
                <div class="card-head">
                    <p class="card-title">Operational Recommendations &amp; Limitations</p>
                    <span class="card-tag">Action Plan</span>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
        hr_wd = bikes[bikes["day_type"] == "Working day"].groupby("hr")["cnt"].mean()
        cas_wd_avg = bikes.loc[bikes["day_type"] == "Working day", "casual"].mean()
        cas_off_aft = bikes.loc[(bikes["day_type"] == "Weekend / holiday") & (bikes["hr"].between(12, 16)), "casual"].mean()
        wx_avg = bikes.groupby("weather")["cnt"].mean()
        rain_drop = (1.0 - wx_avg["Light rain / snow"] / wx_avg["Clear"]) * 100
        rain_mae = diag["err_by_weather"].loc[diag["err_by_weather"]["weather"] == "Light rain / snow", "Mean_MAE"].iloc[0]

        o1, o2, o3 = st.columns(3, gap="medium")
        o1.markdown(
            "**1. Pre-Peak Rebalancing & Night Maintenance**  \n"
            f"Working days spike at `08:00` ({hr_wd.loc[8]:.0f}/hr) and `17:00` ({hr_wd.loc[17]:.0f}/hr). "
            f"Reposition bikes before `07:00` & `16:00`, and schedule repairs in `03:00–05:00` (<{hr_wd.loc[5] + 1:.0f}/hr)."
        )
        o2.markdown(
            "**2. Weekend Casual Membership Drive**  \n"
            f"Casual riders average `{cas_off_aft:.1f}/hr` on weekend/holiday afternoons (`12:00–16:00`) — "
            f"**{cas_off_aft / cas_wd_avg:.1f}×** their working-day average (`{cas_wd_avg:.1f}/hr`). Target park and waterfront docks."
        )
        o3.markdown(
            "**3. Weather & Holiday-Eve Dispatch Rules**  \n"
            f"Light rain cuts demand **{rain_drop:.1f}%** (`MAE {rain_mae:.1f}`); flag holiday eves/bridges (Dec 24, Black Friday, Dec 26) "
            "and observed holidays to avoid mis-allocating trucks."
        )
        st.caption(
            f"**Citation & Limitations:** {DATASET_CITATION}. Data covers 2011–2012 Washington, D.C. system totals only "
            f"(no station-level dock counts, {missing_hrs} outage hours absent, association ≠ causation; estimates only)."
        )
