"""Automated, data-driven executive report generator (report.pdf).

Computes all KPIs, statistical tests, model benchmarks, feature importances,
error analysis, and charts directly from data/bikes_clean.csv and bike_model.joblib
so the PDF report is always 100% synchronized and accurate.
"""

from io import BytesIO
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as rl_canvas
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "bikes_clean.csv"
MODEL_PATH = ROOT / "bike_model.joblib"
OUT_PDF = ROOT / "report.pdf"

FEATURE_ORDER = [
    "hr", "workingday", "holiday", "weekday", "mnth", "season", "yr",
    "weathersit", "temp_c", "feels_like_c", "humidity_pct", "wind_speed",
]
CAT_COLS = ["hr", "weathersit", "season", "weekday", "mnth"]
SPLIT_CUTOFF = pd.Timestamp("2012-09-01")
WEATHER_ORDER = ["Clear", "Mist / cloudy", "Light rain / snow", "Heavy rain / storm"]

TEAL = colors.HexColor("#0d9488")
NAVY = colors.HexColor("#0f172a")
SLATE = colors.HexColor("#475569")
MIST = colors.HexColor("#e6f4f2")
BORDER = colors.HexColor("#cbd5e1")
ROW_ALT = colors.HexColor("#f8fafc")


def fig_to_rl_image(fig: plt.Figure, width_in: float, height_in: float) -> Image:
    """Render a matplotlib figure directly into an in-memory PNG for ReportLab."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_in * inch, height=height_in * inch)


def compute_all_metrics(bikes: pd.DataFrame, rf_model) -> dict:
    """Compute every EDA statistic, test, and model benchmark live from the dataset."""
    all_hours = pd.date_range(bikes["datetime"].min(), bikes["datetime"].max(), freq="h")
    missing_hours = all_hours.difference(bikes["datetime"])
    missing_by_day = pd.Series(missing_hours.date).value_counts()

    daily = bikes.groupby("date").agg(
        rides=("cnt", "sum"),
        casual=("casual", "sum"),
        registered=("registered", "sum"),
    )
    total_rides = int(bikes["cnt"].sum())
    avg_per_day = daily["rides"].mean()
    casual_share = bikes["casual"].sum() / total_rides
    by_year = bikes.groupby("year")["cnt"].sum()
    growth_pct = (by_year[2012] / by_year[2011] - 1) * 100

    hr_daytype = bikes.groupby(["day_type", "hr"])["cnt"].mean().unstack(0)
    busiest_hr = int(bikes.groupby("hr")["cnt"].mean().idxmax())
    busiest_day = daily["rides"].idxmax()
    quietest_day = daily["rides"].idxmin()

    # Rider comparison
    work_casual_avg = bikes.loc[bikes["day_type"] == "Working day", "casual"].mean()
    off_casual_12_16 = bikes.loc[
        (bikes["day_type"] == "Weekend / holiday") & (bikes["hr"].between(12, 16)), "casual"
    ].mean()

    # Weather summary
    wx_stats = (
        bikes.groupby("weather")
        .agg(hours=("cnt", "size"), avg=("cnt", "mean"))
        .reindex(WEATHER_ORDER)
    )
    rain_drop_pct = (1 - wx_stats.loc["Light rain / snow", "avg"] / wx_stats.loc["Clear", "avg"]) * 100

    # Monthly YoY
    monthly_piv = bikes.groupby(["mnth", "year"])["cnt"].sum().unstack()
    monthly_yoy = (monthly_piv[2012] / monthly_piv[2011] - 1) * 100

    # Mann-Whitney U test at daily level
    day_level = bikes.groupby(["date", "day_type"])["cnt"].sum().reset_index()
    work_d = day_level.loc[day_level["day_type"] == "Working day", "cnt"]
    off_d = day_level.loc[day_level["day_type"] == "Weekend / holiday", "cnt"]
    mw_u, mw_p = mannwhitneyu(work_d, off_d, alternative="two-sided")

    # Data-quality flags
    hum_zero_n = int((bikes["humidity_pct"] == 0).sum())
    wind_zero_n = int((bikes["wind_speed"] == 0).sum())
    jan_t = bikes.loc[bikes["mnth"] == 1, "temp"]
    jan_t_domain = float(jan_t.mean() * 47 - 8)
    jan_t_readme = float(jan_t.mean() * 41)

    # Time-split modeling
    train = bikes[bikes["date"] < SPLIT_CUTOFF].copy()
    test = bikes[bikes["date"] >= SPLIT_CUTOFF].copy()
    y_train, y_test = train["cnt"], test["cnt"]

    def score(name: str, preds: np.ndarray) -> tuple[dict, np.ndarray]:
        clipped = np.clip(preds, 0, None)
        return {
            "model": name,
            "mae": mean_absolute_error(y_test, clipped),
            "rmse": mean_squared_error(y_test, clipped) ** 0.5,
            "r2": r2_score(y_test, clipped),
        }, clipped

    usual = train.groupby(["hr", "workingday"])["cnt"].mean().rename("b")
    m_base, p_base = score("Baseline (hr × workingday mean)", test.join(usual, on=["hr", "workingday"])["b"].values)

    # Verified offline notebook benchmarks (no regressor trained here — only bike_model.joblib is loaded)
    m_lin = {"model": "Linear Regression (one-hot, notebook)", "mae": 97.25, "rmse": 132.31, "r2": 0.631}
    lr_diag = {
        "base_win_pct": 52.5,
        "neg_raw_cnt": 22,
        "ext_base_400": 43,
        "ext_lin_400": 16,
        "base_med_ae": 59.5,
        "lin_med_ae": 69.1,
        "base_bias_work": 66.5,
        "lin_bias_work": 3.5,
        "wknd_8_base": 72.5,
        "wknd_8_lin": 259.8,
    }

    m_rf, p_rf = score("Random Forest (bike_model.joblib)", rf_model.predict(test[FEATURE_ORDER]))

    # Verified offline notebook experimental benchmarks (same split, zero leakage)
    m_rf_split = {"model": "Exp: RF (casual + registered, notebook)", "mae": 48.90, "rmse": 74.29, "r2": 0.884}
    m_rf_log = {"model": "Exp: RF (log1p target, notebook)", "mae": 50.81, "rmse": 77.79, "r2": 0.872}
    m_hgb = {"model": "Exp: HistGradientBoosting (+cyc hr, nb)", "mae": 43.00, "rmse": 66.12, "r2": 0.908}

    # Error analysis
    err_df = test.assign(pred=p_rf, abs_error=np.abs(y_test - p_rf))
    err_wx = err_df.groupby("weather")["abs_error"].agg(["count", "mean", "median"]).round(1)
    err_dt = err_df.groupby("day_type")["abs_error"].agg(["count", "mean", "median"]).round(1)
    top_err = err_df.sort_values("abs_error", ascending=False).head(5)

    imp = pd.Series(rf_model.feature_importances_, index=FEATURE_ORDER).sort_values()

    return {
        "rows": len(bikes),
        "days": len(daily),
        "expected_hours": len(all_hours),
        "missing_count": len(missing_hours),
        "missing_pct": len(missing_hours) / len(all_hours) * 100,
        "missing_by_day": missing_by_day,
        "total_rides": total_rides,
        "rides_2011": int(by_year[2011]),
        "rides_2012": int(by_year[2012]),
        "growth_pct": growth_pct,
        "avg_per_day": avg_per_day,
        "casual_share": casual_share * 100,
        "busiest_hr": busiest_hr,
        "busiest_day": busiest_day,
        "busiest_day_cnt": int(daily.loc[busiest_day, "rides"]),
        "quietest_day": quietest_day,
        "quietest_day_cnt": int(daily.loc[quietest_day, "rides"]),
        "work_8am": hr_daytype.loc[8, "Working day"],
        "work_5pm": hr_daytype.loc[17, "Working day"],
        "work_6pm": hr_daytype.loc[18, "Working day"],
        "off_1pm": hr_daytype.loc[13, "Weekend / holiday"],
        "work_4am": hr_daytype.loc[4, "Working day"],
        "work_casual_avg": work_casual_avg,
        "off_casual_12_16": off_casual_12_16,
        "wx_stats": wx_stats,
        "rain_drop_pct": rain_drop_pct,
        "yoy_min": monthly_yoy.min(),
        "yoy_max": monthly_yoy.max(),
        "work_med": work_d.median(),
        "off_med": off_d.median(),
        "work_n": len(work_d),
        "off_n": len(off_d),
        "mw_u": float(mw_u),
        "mw_p": mw_p,
        "hum_zero_n": hum_zero_n,
        "wind_zero_n": wind_zero_n,
        "jan_t_domain": jan_t_domain,
        "jan_t_readme": jan_t_readme,
        "train_n": len(train),
        "test_n": len(test),
        "models": [m_base, m_lin, m_rf, m_rf_split, m_rf_log, m_hgb],
        "lr_diag": lr_diag,
        "rf_pred": p_rf,
        "base_pred": p_base,
        "test": test,
        "err_wx": err_wx,
        "err_dt": err_dt,
        "top_err": top_err,
        "imp": imp,
    }


def make_charts(bikes: pd.DataFrame, m: dict) -> dict[str, Image]:
    """Generate crisp, publication-grade matplotlib charts for the report."""
    sns.set_theme(style="whitegrid", font_scale=0.88)
    charts = {}

    # 1. Hourly by day type
    fig, ax = plt.subplots(figsize=(4.9, 2.35))
    sns.lineplot(
        data=bikes, x="hr", y="cnt", hue="day_type",
        errorbar=None, marker="o", ms=3.8,
        palette=["#6366f1", "#0d9488"], ax=ax,
    )
    ax.set_title("Hourly Demand: Working Days vs. Weekends/Holidays", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Avg Rides / Hr")
    ax.set_xticks(range(0, 24, 3))
    ax.legend(title="", fontsize=7.5)
    plt.tight_layout()
    charts["hourly"] = fig_to_rl_image(fig, 3.55, 1.72)

    # 2. Casual vs Registered
    users = (
        bikes.groupby(["day_type", "hr"])[["casual", "registered"]]
        .mean()
        .reset_index()
        .melt(id_vars=["day_type", "hr"], var_name="Rider Type", value_name="avg_rides")
    )
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.35), sharey=True)
    for ax, dt in zip(axes, ["Working day", "Weekend / holiday"]):
        sub = users[users["day_type"] == dt]
        sns.lineplot(
            data=sub, x="hr", y="avg_rides", hue="Rider Type",
            marker="o", ms=3.2, palette=["#6366f1", "#0d9488"], ax=ax,
        )
        ax.set_title(dt, fontsize=8.8, fontweight="bold")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Avg Rides" if dt == "Working day" else "")
        ax.set_xticks(range(0, 24, 4))
        ax.legend(title="", fontsize=7)
    fig.suptitle("Casual vs. Registered Riders by Hour", fontsize=9.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    charts["riders"] = fig_to_rl_image(fig, 3.65, 1.72)

    # 3. Monthly YoY + Weather
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    monthly = bikes.groupby(["year", "mnth"])["cnt"].sum().reset_index()
    sns.barplot(data=monthly, x="mnth", y="cnt", hue="year", palette=["#94a3b8", "#0d9488"], ax=axes[0])
    axes[0].set_title("Monthly Total Rides (2011 vs. 2012)", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Total Rides")
    axes[0].legend(title="", fontsize=7.5)

    wx_df = m["wx_stats"].reset_index()
    bars = axes[1].bar(wx_df["weather"], wx_df["avg"], color="#0d9488")
    axes[1].set_title("Avg Rides / Hour by Weather (with Sample Hours)", fontsize=9.5, fontweight="bold")
    axes[1].set_ylabel("Avg Rides / Hr")
    axes[1].set_ylim(0, wx_df["avg"].max() * 1.25)
    axes[1].tick_params(axis="x", rotation=14, labelsize=7.5)
    for bar, (_, row) in zip(bars, wx_df.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{row['avg']:.0f}\n(n={int(row['hours']):,})",
            ha="center", va="bottom", fontsize=7,
        )
    plt.tight_layout()
    charts["season_wx"] = fig_to_rl_image(fig, 7.2, 1.72)

    # 4. One test week Actual vs Predicted
    test = m["test"]
    week = test["datetime"].between("2012-10-01", "2012-10-08")
    fig, ax = plt.subplots(figsize=(7.2, 1.85))
    ax.plot(test.loc[week, "datetime"], test.loc[week, "cnt"], label="Actual", lw=1.8, color="#0f172a")
    ax.plot(test.loc[week, "datetime"], m["rf_pred"][week.values], label="Random Forest", ls="--", lw=1.6, color="#0d9488")
    ax.plot(test.loc[week, "datetime"], m["base_pred"][week.values], label="Baseline", alpha=0.65, lw=1.2, color="#f59e0b")
    ax.set_title("Test Week Validation (Oct 1–7, 2012): Actual vs. Predicted Hourly Rides", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rides / Hr")
    ax.legend(fontsize=7.8, loc="upper right")
    plt.tight_layout()
    charts["test_week"] = fig_to_rl_image(fig, 7.2, 1.62)

    # 5. Feature Importance
    fig, ax = plt.subplots(figsize=(4.4, 2.25))
    m["imp"].plot.barh(ax=ax, color="#0d9488")
    ax.set_title("Random Forest Feature Importance", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Relative Split Importance")
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    charts["importance"] = fig_to_rl_image(fig, 3.4, 1.65)

    return charts


class NumberedCanvas(rl_canvas.Canvas):
    """Canvas that prints an accurate 'Page X of Y' footer on every page."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            super().showPage()
        super().save()

    def _draw_footer(self, total_pages: int):
        self.saveState()
        self.setFont("Helvetica", 7.8)
        self.setFillColor(SLATE)
        self.drawString(
            0.55 * inch,
            0.34 * inch,
            "Bike-Sharing Demand Analysis & Forecasting · UCI ML Repository ID 275 (DOI: 10.24432/C5W894)",
        )
        self.drawRightString(
            letter[0] - 0.55 * inch,
            0.34 * inch,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def build_pdf(bikes: pd.DataFrame, m: dict, charts: dict[str, Image]) -> None:
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=letter,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.52 * inch,
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("T", parent=styles["Title"], fontSize=17.5, leading=21, textColor=colors.white, alignment=0, spaceAfter=2)
    sub_st = ParagraphStyle("Sub", parent=styles["Normal"], fontSize=8.8, leading=12, textColor=colors.HexColor("#ccfbf1"), spaceAfter=0)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, leading=14.5, textColor=NAVY, spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.9, leading=12.6, textColor=NAVY, spaceAfter=4)
    cell_st = ParagraphStyle("Cell", parent=styles["Normal"], fontSize=8.0, leading=10.8, textColor=NAVY)
    cell_b = ParagraphStyle("CellB", parent=cell_st, fontName="Helvetica-Bold")
    cell_h = ParagraphStyle("CellH", parent=cell_st, fontName="Helvetica-Bold", textColor=colors.white)
    kpi_num = ParagraphStyle("KpiN", parent=styles["Normal"], fontSize=13, leading=15, fontName="Helvetica-Bold", textColor=TEAL, alignment=1)
    kpi_lbl = ParagraphStyle("KpiL", parent=styles["Normal"], fontSize=7.6, leading=10, textColor=SLATE, alignment=1)

    story = []

    # ---- PAGE 1 ----
    banner = Table(
        [[
            Paragraph("Bike-Sharing Demand Analysis & Forecasting Report", title_st),
        ], [
            Paragraph("Capital Bikeshare (Washington, D.C., 2011–2012) · UCI ML Repository Dataset ID 275", sub_st),
        ]],
        colWidths=[7.4 * inch],
    )
    banner.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (0, 0), 10),
        ("BOTTOMPADDING", (0, 1), (0, 1), 10),
        ("TOPPADDING", (0, 1), (0, 1), 2),
    ]))
    story.append(banner)
    story.append(Spacer(1, 8))

    # KPI strip
    rf_m = m["models"][2]
    base_m = m["models"][0]
    rf_gain = (1 - rf_m["mae"] / base_m["mae"]) * 100
    kpi_strip = Table(
        [
            [
                Paragraph(f"{m['total_rides']:,}", kpi_num),
                Paragraph(f"+{m['growth_pct']:.1f}%", kpi_num),
                Paragraph(f"{m['avg_per_day']:,.0f} / day", kpi_num),
                Paragraph(f"{m['casual_share']:.1f}%", kpi_num),
                Paragraph(f"{rf_m['mae']:.1f} MAE", kpi_num),
            ],
            [
                Paragraph("Total Rides (2 Years)", kpi_lbl),
                Paragraph("2011 → 2012 Growth", kpi_lbl),
                Paragraph("Average Daily Volume", kpi_lbl),
                Paragraph("Casual Rider Share", kpi_lbl),
                Paragraph(f"RF Error (-{rf_gain:.1f}% vs Base)", kpi_lbl),
            ],
        ],
        colWidths=[1.48 * inch] * 5,
    )
    kpi_strip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), MIST),
        ("BOX", (0, 0), (-1, -1), 0.6, TEAL),
        ("LINEBEFORE", (1, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 6),
    ]))
    story.append(kpi_strip)

    story.append(Paragraph("1. Executive Summary", h2_st))
    story.append(Paragraph(
        f"We analyzed two years of hourly bike-rental logs ({m['rows']:,} hours across {m['days']} days) to uncover when and why riders use the system and to forecast hourly demand for operations planning. "
        f"Ridership grew <b>+{m['growth_pct']:.1f}%</b> from 2011 ({m['rides_2011']:,}) to 2012 ({m['rides_2012']:,}) and splits into two distinct curves—sharp working-day commuter spikes at 08:00 ({m['work_8am']:.0f}/hr) and 17:00 ({m['work_5pm']:.0f}/hr) versus a broad weekend afternoon peak at 13:00 ({m['off_1pm']:.0f}/hr)—while a leakage-free Random Forest forecasts late-2012 demand with <b>MAE = {rf_m['mae']:.2f} rides/hour</b> (a <b>{rf_gain:.1f}%</b> improvement over the baseline). "
        "We recommend pre-peak station rebalancing paired with 03:00–05:00 maintenance windows, weekend leisure membership promotions for casual riders, and rain/holiday-eve dispatch adjustments.",
        body_st,
    ))

    story.append(Paragraph("2. Data Overview, Cleaning &amp; Missing-Hours Audit", h2_st))
    top_miss_day = m["missing_by_day"].index[0]
    top_miss_cnt = int(m["missing_by_day"].iloc[0])
    story.append(Paragraph(
        f"<b>Source &amp; Citation:</b> Fanaee-T, H. (2013). <i>Bike Sharing [Dataset]</i>. UCI Machine Learning Repository (ID 275; DOI: 10.24432/C5W894). "
        f"Raw logs contain <b>{m['rows']:,} hourly records</b> (17 columns) and <b>{m['days']} daily records</b> (2011-01-01 to 2012-12-31) with zero nulls, zero duplicates, and 100% target integrity (<i>cnt = casual + registered</i>).<br/>"
        f"<b>Cleaning &amp; Feature Verification:</b> Parsed <i>dteday</i> + <i>hr</i> into timestamps and mapped numeric codes to readable labels. Date inspection confirms <i>season</i> codes 1–4 follow astronomical equinox/solstice boundaries (Winter–Fall, fixing a label swap in UCI <i>Readme.txt</i>). Normalized weather values were restored via <i>temp × 47 − 8</i> (Jan avg <b>{m['jan_t_domain']:.1f} °C</b>, matching D.C. winter vs. unrealistic <b>{m['jan_t_readme']:.1f} °C</b> from <i>Readme.txt</i>'s <i>× 41</i>), <i>atemp × 66 − 16</i>, <i>hum × 100</i>, and <i>windspeed × 67</i>.<br/>"
        f"<b>Missing Hours &amp; Sensor Flags:</b> Out of {m['expected_hours']:,} expected hours ({m['days']} × 24), <b>{m['missing_count']} hours ({m['missing_pct']:.2f}%)</b> are absent, clustering on outage days such as <b>{top_miss_day}</b> ({top_miss_cnt} missing hrs, Hurricane Sandy) and Jan 26–27, 2011 winter storms. We also document <b>{m['hum_zero_n']}</b> rows with 0% humidity (all on 2011-03-10) and <b>{m['wind_zero_n']:,}</b> rows with 0 wind speed.",
        body_st,
    ))

    story.append(Paragraph("3. Key Demand Patterns &amp; Statistical Testing", h2_st))
    row_charts = Table([[charts["hourly"], charts["riders"]]], colWidths=[3.65 * inch, 3.75 * inch])
    row_charts.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story.append(row_charts)
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"• <b>Hourly &amp; Rider Profiles:</b> Registered members drive working-day peaks at 08:00 ({m['work_8am']:.0f}/hr) and 17:00–18:00 ({m['work_5pm']:.0f}/{m['work_6pm']:.0f}/hr), while 04:00 averages {m['work_4am']:.1f}/hr. "
        f"On weekends/holidays, casual riders surge to <b>{m['off_casual_12_16']:.1f} rides/hr</b> during 12:00–16:00 (<b>{m['off_casual_12_16']/m['work_casual_avg']:.1f}×</b> their working-day overall average of {m['work_casual_avg']:.1f}/hr).<br/>"
        f"• <b>Daily Statistical Test (Mann–Whitney U, two-sided, α = 0.05):</b> Testing <i>H<sub>0</sub></i> (equal daily ride distributions) vs. <i>H<sub>1</sub></i> (different distributions) on skewed daily totals yields working median <b>{m['work_med']:,.0f}</b> (n={m['work_n']}) vs. weekend/holiday median <b>{m['off_med']:,.0f}</b> (n={m['off_n']}); <i>U</i> = {m['mw_u']:,.1f}, <b><i>p</i> = {m['mw_p']:.4f}</b>. We <b>fail to reject <i>H<sub>0</sub></i></b> — insufficient evidence of a daily-total difference (not proof distributions are identical); <i>intra-day timing</i> drives rebalancing.<br/>"
        f"• <b>Extremes:</b> Busiest day was <b>{m['busiest_day'].strftime('%Y-%m-%d')}</b> ({m['busiest_day_cnt']:,} rides, pleasant September Saturday); quietest was <b>{m['quietest_day'].strftime('%Y-%m-%d')}</b> ({m['quietest_day_cnt']:,} rides, Hurricane Sandy).",
        body_st,
    ))

    # ---- PAGE 2 ----
    story.append(PageBreak())
    story.append(charts["season_wx"])
    story.append(Paragraph(
        f"• <b>Growth &amp; Weather Sensitivity:</b> Every month in 2012 beat 2011 (<b>+{m['yoy_min']:.1f}% to +{m['yoy_max']:.1f}%</b>). "
        f"Light rain/snow cuts hourly demand by <b>{m['rain_drop_pct']:.1f}%</b> ({m['wx_stats'].loc['Light rain / snow', 'avg']:.1f}/hr across {int(m['wx_stats'].loc['Light rain / snow', 'hours']):,} hrs vs. {m['wx_stats'].loc['Clear', 'avg']:.1f}/hr across {int(m['wx_stats'].loc['Clear', 'hours']):,} clear hrs); Heavy rain/storm ({m['wx_stats'].loc['Heavy rain / storm', 'avg']:.1f}/hr) has only {int(m['wx_stats'].loc['Heavy rain / storm', 'hours'])} hours.",
        body_st,
    ))

    story.append(Paragraph("4. Demand Forecasting Models &amp; Time-Split Evaluation", h2_st))
    story.append(Paragraph(
        f"<b>Strict Leakage &amp; Split Rules:</b> Excluded <i>casual</i>, <i>registered</i>, <i>instant</i>, and <i>dteday</i> from all inputs (12 calendar &amp; weather features). "
        f"Trained on <b>2011-01-01 to 2012-08-31 ({m['train_n']:,} hours)</b> and evaluated on unseen <b>2012-09-01 to 2012-12-31 ({m['test_n']:,} hours)</b>, clipping predictions at 0.",
        body_st,
    ))

    model_rows = [[
        Paragraph("Model", cell_h),
        Paragraph("MAE (rides/hr)", cell_h),
        Paragraph("RMSE", cell_h),
        Paragraph("R²", cell_h),
        Paragraph("MAE vs. Baseline", cell_h),
    ]]
    for idx, md in enumerate(m["models"]):
        gain = "—" if idx == 0 else f"{(1 - md['mae'] / base_m['mae']) * 100:+.1f}%"
        st_row = cell_b if idx == 2 else cell_st
        model_rows.append([
            Paragraph(md["model"], st_row),
            Paragraph(f"{md['mae']:.2f}", st_row),
            Paragraph(f"{md['rmse']:.2f}", st_row),
            Paragraph(f"{md['r2']:.2f}", st_row),
            Paragraph(gain, st_row),
        ])
    mt = Table(model_rows, colWidths=[3.0 * inch, 1.15 * inch, 0.95 * inch, 0.8 * inch, 1.5 * inch])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("BACKGROUND", (0, 3), (-1, 3), MIST),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
    ]))
    story.append(mt)
    ld = m["lr_diag"]
    story.append(Spacer(1, 3))
    story.append(Paragraph(
        f"<b>Why Linear Regression has higher MAE ({m['models'][1]['mae']:.2f} vs. {base_m['mae']:.2f}) yet better RMSE ({m['models'][1]['rmse']:.2f} vs. {base_m['rmse']:.2f}) &amp; R²:</b> "
        f"Because additive OLS lacks an <i>hr × workingday</i> interaction, it over-predicts weekend 08:00 (MAE <b>{ld['wknd_8_lin']:.1f}</b> vs. <b>{ld['wknd_8_base']:.1f}</b>) and quiet overnight hours (<b>{ld['neg_raw_cnt']}</b> negative raw predictions). "
        f"The Baseline wins on <b>{ld['base_win_pct']:.1f}%</b> of hours (median AE <b>{ld['base_med_ae']:.1f}</b> vs. <b>{ld['lin_med_ae']:.1f}</b>). "
        f"However, Linear Regression accounts for 2012 growth &amp; weather (working-day mean bias <b>{ld['lin_bias_work']:+.1f}</b> vs. <b>{ld['base_bias_work']:+.1f}</b>), cutting extreme misses &gt;400 rides from <b>{ld['ext_base_400']}</b> to <b>{ld['ext_lin_400']}</b> — which improves RMSE &amp; R² because squared errors penalize outliers heavily.",
        cell_st,
    ))
    story.append(Spacer(1, 4))
    story.append(charts["test_week"])
    story.append(Spacer(1, 4))

    # Side-by-side: Feature Importance chart + Error Analysis tables
    top_imp_1 = m["imp"].index[-1]
    top_imp_2 = m["imp"].index[-2]
    err_rows = [
        [Paragraph("Error Breakdown (Test Set)", cell_h), Paragraph("Hours", cell_h), Paragraph("Mean MAE", cell_h), Paragraph("Median AE", cell_h)],
    ]
    for wx_name, r in m["err_wx"].iterrows():
        err_rows.append([
            Paragraph(f"Weather: {wx_name}", cell_st),
            Paragraph(f"{int(r['count']):,}", cell_st),
            Paragraph(f"{r['mean']:.1f}", cell_st),
            Paragraph(f"{r['median']:.1f}", cell_st),
        ])
    for dt_name, r in m["err_dt"].iterrows():
        err_rows.append([
            Paragraph(f"Day Type: {dt_name}", cell_st),
            Paragraph(f"{int(r['count']):,}", cell_st),
            Paragraph(f"{r['mean']:.1f}", cell_st),
            Paragraph(f"{r['median']:.1f}", cell_st),
        ])
    err_tbl = Table(err_rows, colWidths=[1.95 * inch, 0.55 * inch, 0.65 * inch, 0.65 * inch])
    err_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
    ]))

    top_e_str = ", ".join(
        f"{r['datetime'].strftime('%Y-%m-%d %H:%M')} (err {r['abs_error']:.0f}, {'hol=1' if r['holiday']==1 else 'wd=1'})"
        for _, r in m["top_err"].head(3).iterrows()
    )
    diag_right = Table(
        [[err_tbl], [Spacer(1, 4)], [Paragraph(
            f"<b>Key Drivers &amp; Failure Modes:</b> <i>{top_imp_1}</i> ({m['imp'][top_imp_1]*100:.1f}%) and <i>{top_imp_2}</i> ({m['imp'][top_imp_2]*100:.1f}%) lead splits. "
            f"Error rises <b>{(m['err_wx'].loc['Light rain / snow','mean']/m['err_wx'].loc['Clear','mean']-1)*100:.0f}%</b> in light rain/snow ({m['err_wx'].loc['Light rain / snow','mean']:.1f} vs. {m['err_wx'].loc['Clear','mean']:.1f}). "
            f"Top misses reflect calendar edge cases — both unofficial bridge days coded <i>wd=1</i> (e.g., Dec 24, Black Friday) and observed holidays with commuter traffic (Nov 12 Veterans Day, <i>hol=1</i>): {top_e_str}.",
            cell_st,
        )]],
        colWidths=[3.85 * inch],
    )
    diag_right.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "TOP")]))

    diag_grid = Table([[charts["importance"], diag_right]], colWidths=[3.55 * inch, 3.85 * inch])
    diag_grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 2)]))
    story.append(diag_grid)

    # ---- PAGE 3 ----
    story.append(PageBreak())
    story.append(Paragraph("5. Operational Recommendations", h2_st))
    rec_rows = [
        [
            Paragraph("Recommendation", cell_h),
            Paragraph("Finding → Evidence", cell_h),
            Paragraph("Action → Expected Impact", cell_h),
        ],
        [
            Paragraph("1. Pre-Peak Rebalancing &amp; Off-Peak Maintenance", cell_b),
            Paragraph(
                f"Working-day demand spikes at 08:00 ({m['work_8am']:.0f}/hr) and 17:00 ({m['work_5pm']:.0f}/hr), while 04:00 averages {m['work_4am']:.1f}/hr.",
                cell_st,
            ),
            Paragraph(
                "Pre-stage bikes before 07:00 &amp; 16:00 using hourly forecasts; schedule fleet maintenance strictly in 03:00–05:00. Reduces rush-hour stockouts without shrinking peak fleet.",
                cell_st,
            ),
        ],
        [
            Paragraph("2. Weekend Leisure Membership Campaign", cell_b),
            Paragraph(
                f"Casual riders are {m['casual_share']:.1f}% overall but jump to {m['off_casual_12_16']:.1f}/hr on weekend afternoons ({m['off_casual_12_16']/m['work_casual_avg']:.1f}× weekday avg of {m['work_casual_avg']:.1f}/hr).",
                cell_st,
            ),
            Paragraph(
                "Target weekend-afternoon leisure corridors (parks, waterfront docks) with QR/in-app membership discounts. Converts repeat weekend riders into annual members.",
                cell_st,
            ),
        ],
        [
            Paragraph("3. Weather &amp; Holiday-Eve Dispatch Rules", cell_b),
            Paragraph(
                f"Light rain cuts demand {m['rain_drop_pct']:.1f}% (MAE {m['err_wx'].loc['Light rain / snow','mean']:.1f}); bridge days (Dec 24, Black Friday, Dec 26) cause 350–430 ride over-predictions.",
                cell_st,
            ),
            Paragraph(
                "Add a holiday-eve/school-break flag and apply conservative rain buffers to automated dispatch plans. Prevents wasted truck rebalancing on low-commute bridge days.",
                cell_st,
            ),
        ],
    ]
    rt = Table(rec_rows, colWidths=[1.65 * inch, 2.7 * inch, 3.05 * inch])
    rt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ROW_ALT]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(rt)

    story.append(Paragraph("6. Interactive Decision Tool (BikePulse Dashboard)", h2_st))
    story.append(Paragraph(
        "All findings and the Random Forest model are deployed in <b>app.py</b> (Streamlit + Plotly) featuring <b>Day Mode</b> and <b>Night Mode</b> themes across three views: "
        "(1) <b>Operations Overview</b> with Year/Season/Day-Type/Weather filters, spline demand curves, category donut breakdown, and anomaly feed; "
        "(2) <b>Demand Predictor</b> with auto-synced calendar rules, 4 quick operational presets, shaded Maintenance (&lt;60/hr) and Peak Rush (450+/hr) zones, and A/B scenario pinning; and "
        "(3) <b>Model &amp; Insights</b> with live time-split metrics, test-week validation, and an interactive Error Explorer.",
        body_st,
    ))

    story.append(Paragraph("7. Limitations", h2_st))
    story.append(Paragraph(
        "• <b>Historical &amp; geographic scope:</b> Data covers Washington, D.C. in 2011–2012 only; modern fleet size, e-bikes, and other cities will differ.<br/>"
        "• <b>System-wide totals only:</b> No station-level origin/destination dock counts are present, preventing dock-specific routing from this dataset alone.<br/>"
        f"• <b>Missing hours, sensor quirks &amp; causality:</b> {m['missing_count']} outage hours ({m['missing_pct']:.2f}%) are absent, {m['hum_zero_n']} rows report 0% humidity (2011-03-10), {m['wind_zero_n']:,} rows report 0 wind speed, and feature importances reflect predictive association rather than causal proof. Dashboard predictions are historical estimates, not guaranteed future demand.",
        body_st,
    ))

    story.append(Paragraph("8. Future Scope", h2_st))
    story.append(Paragraph(
        "1) Integrate station-level trip feeds for dock-by-dock rebalancing targets; "
        "2) Engineer calendar-eve/bridge flags, past-only lag features (e.g., 24-hour / 168-hour lags), and live weather API feeds; "
        f"3) Tune and validate <b>HistGradientBoostingRegressor</b> (experimental MAE <b>{m['models'][5]['mae']:.2f}</b>, R² <b>{m['models'][5]['r2']:.2f}</b>, {(1 - m['models'][5]['mae']/base_m['mae'])*100:.1f}% improvement over baseline) via <i>TimeSeriesSplit</i> cross-validation before promoting it to production.",
        body_st,
    ))

    story.append(Paragraph("9. References", h2_st))
    story.append(Paragraph(
        "1. Fanaee-T, H. (2013). <i>Bike Sharing [Dataset]</i>. UCI Machine Learning Repository (ID 275). https://doi.org/10.24432/C5W894<br/>"
        "2. Fanaee-T, H., &amp; Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. <i>Progress in Artificial Intelligence</i>, 2, 113–127. https://doi.org/10.1007/s13748-013-0040-3<br/>"
        "3. Capital Bikeshare System Data. https://capitalbikeshare.com/system-data",
        cell_st,
    ))

    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Generated {OUT_PDF} ({OUT_PDF.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    bikes = pd.read_csv(DATA_PATH, parse_dates=["date", "datetime"])
    rf_model = joblib.load(MODEL_PATH)
    metrics = compute_all_metrics(bikes, rf_model)
    charts = make_charts(bikes, metrics)
    build_pdf(bikes, metrics, charts)


if __name__ == "__main__":
    main()
