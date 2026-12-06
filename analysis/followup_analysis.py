"""
Follow-up analysis on the OUTPUT database.

Extracts the Spark result tables from PostgreSQL (via SQLAlchemy) into pandas,
exports each one to CSV, runs statistical tests that are awkward to express in
Spark, and produces the figures used in the report.

  results/csv/*.csv        extracted result tables
  results/figures/*.png    report figures
  results/stats.txt        statistical test output

Run modes (same as the Spark jobs):
  RUN_MODE=cluster (default) : read tables from PostgreSQL
  RUN_MODE=local             : read Parquet tables from OUTPUT_DIR (smoke test only)
"""
import os
import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(OUT, "figures")
CSV = os.path.join(OUT, "csv")
for d in (FIG, CSV):
    os.makedirs(d, exist_ok=True)

RUN_MODE = os.environ.get("RUN_MODE", "cluster")
TABLES = ["data_quality", "hourly_demand", "weather_band_summary", "rain_penalty_by_hour",
          "cell_crime_ridership", "crime_quintile_summary", "cell_correlations",
          "model_metrics", "feature_importance", "hourly_predictions"]


# ---------------------------------------------------------------------------
# Extract
# ---------------------------------------------------------------------------
def load_tables():
    tables = {}
    if RUN_MODE == "local":
        for t in TABLES:
            files = glob.glob(os.path.join(os.environ["OUTPUT_DIR"], t, "*.parquet"))
            tables[t] = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    else:
        from sqlalchemy import create_engine
        url = (f"postgresql+psycopg2://{os.environ['PG_USER']}:{os.environ['PG_PASSWORD']}"
               f"@{os.environ['PG_HOST']}:{os.environ['PG_PORT']}/{os.environ['PG_DB']}")
        engine = create_engine(url)
        for t in TABLES:
            tables[t] = pd.read_sql_table(t, engine)
    for t, df in tables.items():
        df.to_csv(os.path.join(CSV, f"{t}.csv"), index=False)
        print(f"[extract] {t}: {len(df):,} rows -> results/csv/{t}.csv")
    return tables


T = load_tables()
report = []


def log(line=""):
    print(line)
    report.append(line)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


hourly = T["hourly_demand"].copy()
hourly["hour_ts"] = pd.to_datetime(hourly["hour_ts"])
hourly = hourly.sort_values("hour_ts")

log("=" * 70)
log("DATA QUALITY")
log(T["data_quality"].to_string(index=False))

# ---------------------------------------------------------------------------
# Analysis 1 - weather sensitivity, members vs casual riders
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("ANALYSIS 1 - Weather sensitivity of demand (OLS on log hourly rides, HAC SEs)")
formula_rhs = ("temp_c + I(temp_c**2) + precip_mm + snow_cm + wind_kmh + humidity"
               " + C(hour) + C(dow) + C(month_num)")
coef_rows = []
for group in ["rides_member", "rides_casual"]:
    hourly[f"log_{group}"] = np.log1p(hourly[group])
    m = smf.ols(f"log_{group} ~ {formula_rhs}", data=hourly).fit(
        cov_type="HAC", cov_kwds={"maxlags": 24})
    log(f"\n{group}: R2={m.rsquared:.3f}, n={int(m.nobs)}")
    for v in ["temp_c", "I(temp_c ** 2)", "precip_mm", "snow_cm", "wind_kmh", "humidity"]:
        b, p = m.params[v], m.pvalues[v]
        pct = 100 * (np.exp(b) - 1)
        log(f"  {v:<16} b={b:+.4f}  ({pct:+.2f}% per unit)  p={p:.3g}")
        coef_rows.append({"group": group, "variable": v, "coef": b,
                          "pct_effect": pct, "p_value": p})
pd.DataFrame(coef_rows).to_csv(os.path.join(CSV, "ols_weather_coefficients.csv"), index=False)

# Mann-Whitney: weekday commute peaks, wet vs dry
peak = hourly[(hourly.is_weekend == 0) & (hourly.hour.isin([7, 8, 16, 17, 18]))].copy()
peak["wet"] = (peak.precip_mm > 0) | (peak.snow_cm > 0)
log("\nWeekday commute-peak hours, wet vs dry (Mann-Whitney U):")
for group in ["rides_member", "rides_casual"]:
    wet, dry = peak.loc[peak.wet, group], peak.loc[~peak.wet, group]
    if len(wet) > 0 and len(dry) > 0:
        u, p = stats.mannwhitneyu(wet, dry, alternative="two-sided")
        log(f"  {group}: median wet={wet.median():.0f} dry={dry.median():.0f} "
            f"change={100*(wet.median()/dry.median()-1):+.1f}%  U={u:.0f} p={p:.3g}")

# Figure 1: rides per hour by temperature band, dry hours
wb = T["weather_band_summary"]
dry = wb[wb.condition == "dry"].pivot_table(index="temp_band", columns="member_casual",
                                            values="rides_per_hour")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
for col, style in zip(dry.columns, ["-o", "-s"]):
    ax.plot(dry.index, dry[col], style, label=col)
ax.set_xlabel("Temperature band (°C, lower bound)")
ax.set_ylabel("Average rides per hour")
ax.set_title("Demand by temperature (dry hours)")
ax.legend(); ax.grid(alpha=0.3)
save(fig, "fig1_temp_demand.png")

# Figure 2: rain penalty by hour of day, weekdays
rp = T["rain_penalty_by_hour"]
rp = rp[rp.is_weekend == 0].sort_values("hour")
fig, ax = plt.subplots(figsize=(6.5, 3.8))
x = np.arange(len(rp))
ax.bar(x - 0.2, rp.member_pct_change, 0.4, label="member")
ax.bar(x + 0.2, rp.casual_pct_change, 0.4, label="casual")
ax.set_xticks(x); ax.set_xticklabels(rp.hour)
ax.axhline(0, color="black", lw=0.8)
ax.set_xlabel("Hour of day (weekdays)"); ax.set_ylabel("% change, wet vs dry hours")
ax.set_title("Rain/snow penalty on demand by hour")
ax.legend(); ax.grid(axis="y", alpha=0.3)
save(fig, "fig2_rain_penalty.png")

# ---------------------------------------------------------------------------
# Analysis 2 - crime exposure and ridership behaviour per grid cell
# ---------------------------------------------------------------------------
cells = T["cell_crime_ridership"].copy()
log("\n" + "=" * 70)
log(f"ANALYSIS 2 - Crime vs ridership across {len(cells)} grid cells")
for metric in ["trips", "night_share", "casual_share", "ebike_share"]:
    rho, p = stats.spearmanr(cells.crimes_violent, cells[metric])
    log(f"  Spearman(violent crimes, {metric:<13}) rho={rho:+.3f} p={p:.3g}")

# Night share controlling for activity level (more trips -> more people -> more crime)
cells["log_violent"] = np.log1p(cells.crimes_violent)
cells["log_trips"] = np.log(cells.trips)
m2 = smf.ols("night_share ~ log_violent + log_trips + casual_share", data=cells).fit(cov_type="HC3")
log("\nOLS night_share ~ log(violent+1) + log(trips) + casual_share (HC3 SEs)")
log(m2.summary().tables[1].as_text())

groups = [g.night_share.values for _, g in cells.groupby("violent_quintile")]
if len(groups) > 1:
    h, p = stats.kruskal(*groups)
    log(f"\nKruskal-Wallis night_share across violent-crime quintiles: H={h:.2f} p={p:.3g}")

q = T["crime_quintile_summary"].sort_values("violent_quintile")
log("\nQuintile summary:")
log(q.to_string(index=False))

# Figure 3: scatter trips vs violent crime
fig, ax = plt.subplots(figsize=(6.5, 4))
sc = ax.scatter(cells.crimes_violent + 1, cells.trips, c=cells.night_share, s=10,
                cmap="viridis", alpha=0.8)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Violent crimes in cell + 1 (log)"); ax.set_ylabel("Trips started in cell (log)")
ax.set_title("Grid cells: ridership vs violent crime")
fig.colorbar(sc, ax=ax, label="Night-time share of trips")
save(fig, "fig3_cells_scatter.png")

# Figure 4: behaviour by quintile
fig, ax = plt.subplots(figsize=(6.5, 3.8))
x = np.arange(len(q))
ax.bar(x - 0.27, 100 * q.night_share, 0.27, label="night share %")
ax.bar(x, 100 * q.casual_share, 0.27, label="casual share %")
ax.bar(x + 0.27, 100 * q.ebike_share, 0.27, label="e-bike share %")
ax.set_xticks(x); ax.set_xticklabels([f"Q{int(v)}" for v in q.violent_quintile])
ax.set_xlabel("Violent-crime quintile of cell (Q1 lowest)"); ax.set_ylabel("% of trips")
ax.set_title("Trip mix by local violent-crime level")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
save(fig, "fig4_quintiles.png")

# Figure 5: map of cells (centroids) coloured by violent crime per 1k trips
fig, ax = plt.subplots(figsize=(5, 6))
sc = ax.scatter(cells.centroid_lon, cells.centroid_lat, c=np.log1p(cells.violent_per_1k_trips),
                s=np.clip(cells.trips / cells.trips.max() * 80, 3, 80), cmap="magma_r")
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title("Cells: size = trips, colour = log violent/1k trips")
fig.colorbar(sc, ax=ax)
save(fig, "fig5_cell_map.png")

# ---------------------------------------------------------------------------
# Analysis 3 - demand model evaluation
# ---------------------------------------------------------------------------
log("\n" + "=" * 70)
log("ANALYSIS 3 - Hourly demand prediction (hold-out = last 25% of period)")
log(T["model_metrics"].to_string(index=False))
log("\nGBT feature importance:")
log(T["feature_importance"].to_string(index=False))

pred = T["hourly_predictions"].copy()
pred["hour_ts"] = pd.to_datetime(pred["hour_ts"])
pred = pred.sort_values("hour_ts")
pred["abs_err"] = (pred.actual_rides - pred.predicted_rides).abs()
pred["wet"] = np.where(pred.precip_mm > 0, "wet", "dry")
log("\nMAE of GBT by weather (are wet hours harder to predict?):")
log(pred.groupby("wet").abs_err.agg(["count", "mean"]).round(1).to_string())

# Figure 6: actual vs predicted (first 14 days of test period)
first = pred[pred.hour_ts < pred.hour_ts.min() + pd.Timedelta(days=14)]
fig, ax = plt.subplots(figsize=(7.5, 3.5))
ax.plot(first.hour_ts, first.actual_rides, label="actual", lw=1)
ax.plot(first.hour_ts, first.predicted_rides, label="GBT predicted", lw=1)
ax.set_ylabel("Rides per hour"); ax.set_title("Hold-out period: actual vs predicted (14 days)")
ax.legend(); ax.grid(alpha=0.3)
fig.autofmt_xdate()
save(fig, "fig6_pred_vs_actual.png")

# Figure 7: feature importance
fi = T["feature_importance"].sort_values("importance")
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.barh(fi.feature, fi.importance)
ax.set_xlabel("Importance (GBT)"); ax.set_title("Drivers of hourly demand")
save(fig, "fig7_feature_importance.png")

with open(os.path.join(OUT, "stats.txt"), "w") as fh:
    fh.write("\n".join(report))
print("\n[done] figures in results/figures, statistics in results/stats.txt")
