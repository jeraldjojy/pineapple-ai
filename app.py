"""PineappleAI - Web Interface.  Run:  streamlit run app.py"""
import datetime as dt
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import engine

st.set_page_config(page_title="PineappleAI", page_icon="🍍", layout="wide")

@st.cache_resource
def get_models():
    df = engine.load_all()
    return df, engine.train(df)

df, models = get_models()

st.title("🍍 PineappleAI")
st.caption("AI-Powered Decision Support for Pineapple Production Planning — "
           "Green & Ripe Forecasting, Risk Analysis, Profit & Planning Proposals")
st.markdown("Built on 5 years of real data: **prices + weather + festivals + fuel**.")
st.markdown("---")

st.sidebar.header("Your Farm & Plan")
farm_name = st.sidebar.text_input("Farm / Farmer name", "Vazhakulam Farm")
plant_date = st.sidebar.date_input("Planned induction / planting date", dt.date.today())
season = st.sidebar.selectbox("Season", ["normal", "summer"])
area = st.sidebar.number_input("Cultivated area (acres)", 0.5, 500.0, 5.0, 0.5)
yield_per_acre = st.sidebar.number_input("Yield (kg per acre)", 0, 100000, 20000, 500)
cost_per_acre = st.sidebar.number_input("Production cost (₹ per acre)", 0, 10000000, 150000, 5000)

g_days = engine.GROWTH_DAYS[season]["green"]
r_days = engine.GROWTH_DAYS[season]["ripe"]
green_harvest = plant_date + dt.timedelta(days=g_days)
ripe_harvest = plant_date + dt.timedelta(days=r_days)

green_fc = engine.forecast(models, "green", green_harvest)
ripe_fc = engine.forecast(models, "ripe", ripe_harvest)
green_risk = engine.assess_risk(green_fc, df["Green Price"].values)
ripe_risk = engine.assess_risk(ripe_fc, df["Ripe Price"].values)
rec = engine.recommend(green_fc, ripe_fc, green_risk, ripe_risk)

st.subheader(f"Plan for {farm_name}")
c1, c2, c3 = st.columns(3)
c1.metric("Induction date", plant_date.strftime("%d %b %Y"))
c2.metric(f"Green harvest (~{g_days}d)", green_harvest.strftime("%d %b %Y"))
c3.metric(f"Ripe harvest (~{r_days}d)", ripe_harvest.strftime("%d %b %Y"))
st.markdown("---")

def rc(level): return {"Low":"🟢","Medium":"🟡","High":"🔴"}[level]

col_g, col_r = st.columns(2)
with col_g:
    st.markdown("### 🟩 Green Pineapple")
    st.caption("Sold outside Kerala. Model uses: weather + festivals + fuel + season.")
    st.metric("Expected price range", f"₹{green_fc['low']} – ₹{green_fc['high']} /kg", f"central ₹{green_fc['mid']}")
    st.progress(green_fc["confidence"]/100, text=f"Confidence: {green_fc['confidence']}%")
    st.write(f"**Risk: {rc(green_risk['level'])} {green_risk['level']}**")
    for r in green_risk["reasons"]: st.write(f"- {r}")
with col_r:
    st.markdown("### 🟨 Ripe Pineapple")
    st.caption("Sold inside Kerala. Model uses: festivals + fuel + season (weather excluded — did not help).")
    st.metric("Expected price range", f"₹{ripe_fc['low']} – ₹{ripe_fc['high']} /kg", f"central ₹{ripe_fc['mid']}")
    st.progress(ripe_fc["confidence"]/100, text=f"Confidence: {ripe_fc['confidence']}%")
    st.write(f"**Risk: {rc(ripe_risk['level'])} {ripe_risk['level']}**")
    for r in ripe_risk["reasons"]: st.write(f"- {r}")
st.markdown("---")

st.subheader("🧭 Recommendation")
st.success(rec["primary"])
st.info(rec["hedge"])
st.markdown("---")

st.subheader("📋 Planning Proposals")
plans = engine.planning_proposals(models, plant_date, season, area, yield_per_acre, cost_per_acre)
p1, ps, p2, p3 = plans["single"], plans["split"], plans["staggered"], plans["best_timing"]

st.markdown(f"**1. {p1['name']}**")
st.write(p1["desc"])
st.write(f"Expected profit: **₹{p1['expected_profit']:,}**  |  Worst case: ₹{p1['worst_profit']:,}  |  {p1['risk']}")

st.markdown(f"**2. {ps['name']}**  ⭐ recommended — starts on your date")
st.write(ps["desc"] + "  " + ps["risk"])
st.table(pd.DataFrame(ps["batches"]))
st.write(f"Expected profit: **₹{ps['expected_profit']:,}**")

st.markdown(f"**3. {p2['name']}**")
st.write(p2["desc"] + "  " + p2["risk"])
st.table(pd.DataFrame(p2["batches"]))
st.write(f"Expected profit: **₹{p2['expected_profit']:,}**")

st.markdown(f"**4. {p3['name']}**")
st.write(p3["desc"])
st.write(f"Expected profit: **₹{p3['expected_profit']:,}**")
scan_df = pd.DataFrame(p3["scan"], columns=["Induction date", "Exp. ripe price"])
scan_df["Exp. ripe price"] = pd.to_numeric(scan_df["Exp. ripe price"], errors="coerce")
st.caption("Expected ripe price for each possible induction date over the next 60 days:")
fig_scan, ax_scan = plt.subplots(figsize=(11, 3.5))
ax_scan.plot(scan_df["Induction date"], scan_df["Exp. ripe price"], marker="o", color="#2e7d32", linewidth=2)
best_i = scan_df["Exp. ripe price"].idxmax()
ax_scan.scatter([scan_df["Induction date"][best_i]], [scan_df["Exp. ripe price"][best_i]], color="red", s=120, zorder=5, label="Best window")
ax_scan.set_ylabel("Exp. ripe price (Rs/kg)")
ax_scan.set_xlabel("Induction date")
ax_scan.tick_params(axis="x", rotation=90)
ax_scan.grid(alpha=0.3)
ax_scan.legend()
st.pyplot(fig_scan)
st.markdown("---")

st.subheader("📈 Historical Prices (5 years)")
fig, ax = plt.subplots(figsize=(11,4))
ax.plot(df["Date"], df["Green Price"], label="Green", linewidth=0.7)
ax.plot(df["Date"], df["Ripe Price"], label="Ripe", linewidth=0.7)
ax.scatter([pd.Timestamp(green_harvest)], [green_fc["mid"]], color="green", s=60, zorder=5, label="Green forecast")
ax.scatter([pd.Timestamp(ripe_harvest)], [ripe_fc["mid"]], color="orange", s=60, zorder=5, label="Ripe forecast")
ax.set_ylabel("₹/kg"); ax.legend(); ax.grid(alpha=0.3)
st.pyplot(fig)

with st.expander("ℹ️ How accurate is this? (read before presenting)"):
    st.write(f"""
    **Backtest error (walk-forward validation):** Green ≈ ₹{green_fc['mae']}/kg, Ripe ≈ ₹{ripe_fc['mae']}/kg average error.

    This is honest, not a weakness. Forecasting prices 4 months ahead is fundamentally uncertain, which is why this system outputs a **range + confidence + risk**, not a single fake-precise number.

    **Factors were selected by evidence:** each was added only if it improved the walk-forward backtest. Weather helped Green (export-driven) but not Ripe (local demand-driven), so it was kept for Green and dropped for Ripe.
    """)
st.caption("⚠️ Cannot predict sudden shocks (floods, strikes, fuel spikes). Decision support, not a guarantee.")
