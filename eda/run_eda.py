"""
PineappleAI - Exploratory Data Analysis
Run from the project root:   python eda/run_eda.py
Saves charts to eda/charts/ and a text summary to eda/eda_summary.txt.
Uses only pandas, numpy and matplotlib (no statsmodels needed).
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_loader import load_prices  # noqa: E402

OUT = os.path.join(ROOT, "eda", "charts")
os.makedirs(OUT, exist_ok=True)

COLS = ["Special Grade Green Price", "Green Price", "Ripe Price"]
SHORT = {"Special Grade Green Price": "Special Grade Green",
         "Green Price": "Green", "Ripe Price": "Ripe"}

df = load_prices().drop_duplicates(subset="Date")
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
ts = df.set_index("Date")

lines = []


def say(text=""):
    print(text)
    lines.append(text)


# ---------------------------------------------------------------- 0. data check
full = pd.date_range(df["Date"].min(), df["Date"].max(), freq="D")
say("=== DATA CHECK ===")
say(f"Rows: {len(df)}   Range: {df['Date'].min().date()} to {df['Date'].max().date()}")
say(f"Missing days: {len(full.difference(df['Date']))}   "
    f"Duplicate dates: {int(df['Date'].duplicated().sum())}   "
    f"Nulls: {int(df[COLS].isnull().sum().sum())}")
say("")
say(df[COLS].describe().round(1).to_string())
say("")

# ---------------------------------------------------------------- 1. full series
fig, ax = plt.subplots(figsize=(14, 6))
for c in COLS:
    ax.plot(df["Date"], df[c], label=SHORT[c], alpha=0.8)
ax.set_title("Vazhakulam pineapple prices, 2021-2026")
ax.set_xlabel("Date")
ax.set_ylabel("Price (Rs/kg)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_full_timeseries.png"), dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 2. monthly seasonality
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, c in zip(axes, ["Green Price", "Ripe Price"]):
    data = [df.loc[df["Month"] == m, c].values for m in range(1, 13)]
    ax.boxplot(data)
    ax.set_xticklabels(list(range(1, 13)))   # works on old and new matplotlib
    ax.set_title(f"{SHORT[c]} price by month")
    ax.set_xlabel("Month")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Price (Rs/kg)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_monthly_seasonality.png"), dpi=110)
plt.close(fig)

say("=== MONTHLY AVERAGE PRICE (Rs/kg) ===")
say(df.groupby("Month")[["Green Price", "Ripe Price"]].mean().round(1).to_string())
say("")

# ---------------------------------------------------------------- 3. year over year
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for ax, c in zip(axes, ["Green Price", "Ripe Price"]):
    for yr in sorted(df["Year"].unique()):
        sub = df[df["Year"] == yr]
        ax.plot(sub["Date"].dt.dayofyear, sub[c], label=str(yr), alpha=0.85)
    ax.set_title(f"{SHORT[c]} price, year over year")
    ax.set_xlabel("Day of year")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("Price (Rs/kg)")
axes[1].legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_year_over_year.png"), dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 4. decomposition
# Classical additive decomposition on weekly means (period = 52 weeks).
# Trend = centred 52-week moving average; seasonal = mean detrended value per
# week-of-year; residual = what is left.
weekly = ts[COLS].resample("W").mean()
fig_rows = []
for c in ["Green Price", "Ripe Price"]:
    s = weekly[c]
    trend = s.rolling(52, center=True).mean()
    detr = s - trend
    wk = detr.index.isocalendar().week.values
    seas_by_wk = detr.groupby(wk).mean()
    seasonal = pd.Series([seas_by_wk[w] for w in wk], index=s.index)
    resid = s - trend - seasonal
    fig_rows.append((c, s, trend, seasonal, resid))

    var_total = s.var()
    say(f"=== DECOMPOSITION ({SHORT[c]}) - share of weekly variance ===")
    say(f"  seasonal component variance / total: {seasonal.var() / var_total:.0%}")
    say(f"  trend component variance / total   : {trend.dropna().var() / var_total:.0%}")
    say(f"  residual variance / total          : {resid.dropna().var() / var_total:.0%}")
    say("")

fig, axes = plt.subplots(4, 2, figsize=(16, 11), sharex=True)
for j, (c, s, trend, seasonal, resid) in enumerate(fig_rows):
    for i, (ser, name) in enumerate([(s, "Observed (weekly mean)"),
                                     (trend, "Trend (52-week moving avg)"),
                                     (seasonal, "Seasonal"),
                                     (resid, "Residual")]):
        axes[i, j].plot(ser.index, ser.values)
        axes[i, j].set_title(f"{SHORT[c]}: {name}", fontsize=10)
        axes[i, j].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "04_decomposition.png"), dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 5. rolling stats
fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
for ax, c in zip(axes, ["Green Price", "Ripe Price"]):
    rm = df[c].rolling(90).mean()
    rs = df[c].rolling(90).std()
    ax.plot(df["Date"], df[c], alpha=0.35, label="Price")
    ax.plot(df["Date"], rm, color="red", label="90-day rolling mean")
    ax.plot(df["Date"], rs, color="green", label="90-day rolling std")
    ax.set_title(f"{SHORT[c]}: rolling mean and std (stationarity check)")
    ax.grid(alpha=0.3)
    ax.legend()
    say(f"=== ROLLING STATS ({SHORT[c]}) ===")
    say(f"  rolling mean range: {rm.min():.1f} to {rm.max():.1f}   "
        f"rolling std range: {rs.min():.1f} to {rs.max():.1f}")
say("  -> mean and spread both drift over time: the raw series is NOT stationary.")
say("")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "05_rolling_stationarity.png"), dpi=110)
plt.close(fig)


# ---------------------------------------------------------------- 6. ACF
def acf(x, nlags):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    r = np.correlate(x, x, mode="full")[len(x) - 1:]
    r = r / r[0]
    return r[: nlags + 1]


NLAGS = 400
fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
say("=== AUTOCORRELATION at the harvest horizon ===")
for ax, c in zip(axes, ["Green Price", "Ripe Price"]):
    a = acf(df[c].values, NLAGS)
    ax.stem(range(NLAGS + 1), a, markerfmt=" ", basefmt="k-")
    ax.axvspan(90, 120, color="red", alpha=0.15, label="90-120 day window")
    ax.axvline(365, color="orange", linestyle="--", label="1 year")
    ax.set_title(f"{SHORT[c]}: autocorrelation up to {NLAGS} days")
    ax.set_xlabel("Lag (days)")
    ax.grid(alpha=0.3)
    ax.legend()
    say(f"  {SHORT[c]:6s}  lag 30: {a[30]:+.2f}   lag 90: {a[90]:+.2f}   "
        f"lag 100: {a[100]:+.2f}   lag 120: {a[120]:+.2f}   lag 365: {a[365]:+.2f}")
axes[0].set_ylabel("Correlation")
say("")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "06_acf.png"), dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 7. correlation
say("=== CORRELATION BETWEEN PRICE GRADES ===")
say(df[COLS].corr().round(3).to_string())
say("")

with open(os.path.join(ROOT, "eda", "eda_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print(f"Charts saved to {OUT}")
