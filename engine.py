"""
PineappleAI - Forecasting Engine v2
-----------------------------------
Uses REAL factors: weather, festivals, fuel — but only the ones shown to
IMPROVE each track's accuracy (see experiment.py):
  - Green: date + weather + festival + fuel
  - Ripe : date + festival + fuel   (weather dropped: it hurt accuracy)
Outputs price RANGE + confidence + risk, plus a PLANNING PROPOSALS engine.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from data_loader import build_feature_table

GROWTH_DAYS = {
    "normal": {"green": 115, "ripe": 123},
    "summer": {"green": 135, "ripe": 143},
}

BASE = ["sin_doy", "cos_doy", "t", "month"]
WEATHER = ["rain_7d", "rain_30d", "temp_30d", "humidity_pct"]
FESTIVAL = ["days_to_major_festival", "days_to_any_festival", "festival_soon"]
FUEL = ["diesel_30d"]

FEATURES = {
    "green": BASE + WEATHER + FESTIVAL + FUEL,
    "ripe":  BASE + FESTIVAL + FUEL,
}
TARGET_COL = {"green": "Green Price", "ripe": "Ripe Price"}


def load_all():
    return build_feature_table()


def _seasonal_lookup(df):
    d = df.copy()
    d["doy"] = d["Date"].dt.dayofyear
    cols = list(set(WEATHER + FUEL + FESTIVAL))
    return d.groupby("doy")[cols].mean()


def train(df):
    models = {}
    seasonal = _seasonal_lookup(df)
    for track in ["green", "ripe"]:
        feats = FEATURES[track]
        d = df.dropna(subset=feats + [TARGET_COL[track]]).reset_index(drop=True)
        X = d[feats].values
        y = d[TARGET_COL[track]].values
        split = int(len(d) * 0.8)
        m_bt = GradientBoostingRegressor(n_estimators=900, max_depth=12,
                                         learning_rate=0.03, random_state=42)
        m_bt.fit(X[:split], y[:split])
        mae = mean_absolute_error(y[split:], m_bt.predict(X[split:]))

        def qmodel(alpha):
            m = GradientBoostingRegressor(loss="quantile", alpha=alpha,
                                          n_estimators=900, max_depth=12,
                                          learning_rate=0.05, random_state=42)
            m.fit(X, y)
            return m

        models[track] = {"low": qmodel(0.10), "mid": qmodel(0.50),
                         "high": qmodel(0.90), "mae": mae, "feats": feats}
    models["_seasonal"] = seasonal
    models["_data"] = df
    return models


def _feature_row(models, track, target_date):
    ts = pd.Timestamp(target_date)
    doy = ts.dayofyear
    seasonal = models["_seasonal"]
    if doy in seasonal.index:
        srow = seasonal.loc[doy]
    else:
        pos = (seasonal.index - doy).to_series().abs().values.argmin()
        srow = seasonal.iloc[pos]
    data_min = models["_data"]["Date"].min()
    values = {
        "sin_doy": np.sin(2 * np.pi * doy / 365.25),
        "cos_doy": np.cos(2 * np.pi * doy / 365.25),
        "t": (ts - data_min).days,
        "month": ts.month,
    }
    for col in set(WEATHER + FUEL + FESTIVAL):
        values[col] = float(srow[col])
    feats = models[track]["feats"]
    return np.array([[values[f] for f in feats]])


def forecast(models, track, target_date):
    X = _feature_row(models, track, target_date)
    low = float(models[track]["low"].predict(X)[0])
    mid = float(models[track]["mid"].predict(X)[0])
    high = float(models[track]["high"].predict(X)[0])
    low, high = min(low, high), max(low, high)
    mid = min(max(mid, low), high)
    spread = high - low
    conf = max(0, min(100, 100 - (spread / mid * 100))) if mid > 0 else 0
    return {"low": round(low, 1), "mid": round(mid, 1), "high": round(high, 1),
            "confidence": round(conf), "mae": round(models[track]["mae"], 1)}


def assess_risk(fc, historical_prices):
    mid = fc["mid"]
    spread = fc["high"] - fc["low"]
    hist_avg = float(np.mean(historical_prices))
    reasons, score = [], 0
    if spread > 0.4 * mid:
        score += 2; reasons.append("Wide predicted price range (high uncertainty).")
    elif spread > 0.25 * mid:
        score += 1; reasons.append("Moderate price uncertainty.")
    if mid < 0.8 * hist_avg:
        score += 2; reasons.append("Forecast well below historical average.")
    elif mid < hist_avg:
        score += 1; reasons.append("Forecast slightly below historical average.")
    level = "High" if score >= 3 else ("Medium" if score >= 1 else "Low")
    if level == "Low":
        reasons.append("Forecast stable and near/above historical average.")
    return {"level": level, "reasons": reasons}


def recommend(green_fc, ripe_fc, green_risk, ripe_risk):
    g, r = green_fc["mid"], ripe_fc["mid"]
    if r > g * 1.1:
        primary = ("Let the fruit RIPEN and sell inside Kerala — ripe prices "
                   "are forecast meaningfully higher.")
    elif g > r * 1.1:
        primary = ("Harvest GREEN and sell to outside-Kerala markets — green "
                   "prices are forecast meaningfully higher.")
    else:
        primary = ("Green and ripe prices are forecast similar. Choose based "
                   "on your transport and buyer access.")
    if "High" in (green_risk["level"], ripe_risk["level"]):
        hedge = ("Risk is elevated — use STAGGERED induction (see planning "
                 "proposals below) to spread market risk.")
    else:
        hedge = ("Risk is manageable — a single induction is reasonable, but "
                 "staggering still smooths price swings.")
    return {"primary": primary, "hedge": hedge}


def planning_proposals(models, plant_date, season, area, yield_per_acre,
                       cost_per_acre):
    plant_date = pd.Timestamp(plant_date)
    g_days = GROWTH_DAYS[season]["green"]
    r_days = GROWTH_DAYS[season]["ripe"]
    total_kg = area * yield_per_acre

    def profit(price, kg):
        return price * kg - (cost_per_acre * kg / yield_per_acre)

    gfc = forecast(models, "green", plant_date + pd.Timedelta(days=g_days))
    rfc = forecast(models, "ripe", plant_date + pd.Timedelta(days=r_days))
    best_single = "ripe" if rfc["mid"] > gfc["mid"] else "green"
    single_price = max(rfc["mid"], gfc["mid"])
    plan_single = {
        "name": "Single-batch plan",
        "desc": f"Induce all {area} acres on {plant_date.date()}. "
                f"Best sold as {best_single} at ~Rs {single_price}/kg.",
        "expected_profit": round(profit(single_price, total_kg)),
        "worst_profit": round(profit(min(rfc['low'], gfc['low']), total_kg)),
        "risk": "Concentrated — whole crop hits one market window.",
    }

    # ---- OPTIMIZED staggered plan --------------------------------------
    # Scan candidate induction dates, score each by best expected price,
    # then allocate crop weighted toward the best windows (profit-tilted),
    # capped so no single window exceeds MAX_SHARE (respects forecast noise).
    MAX_SHARE = 0.45      # never bet more than 45% on one window
    TILT = 4.0            # higher = more aggressive tilt to best windows
    MIN_SHARE = 0.05      # windows below this are dropped entirely

    candidates = []
    for offset in range(0, 46, 5):          # every 5 days for 45 days
        bd = plant_date + pd.Timedelta(days=offset)
        rf = forecast(models, "ripe", bd + pd.Timedelta(days=r_days))
        gf = forecast(models, "green", bd + pd.Timedelta(days=g_days))
        use = "ripe" if rf["mid"] > gf["mid"] else "green"
        price = max(rf["mid"], gf["mid"])
        candidates.append({"date": bd, "use": use, "price": price})

    prices = np.array([c["price"] for c in candidates])
    n = len(prices)
    # A single window can hold at most MAX_SHARE. To allocate 100%, we need
    # at least ceil(1/MAX_SHARE) windows kept. With MAX_SHARE=0.45 that's 3.
    MIN_WINDOWS = int(np.ceil(1.0 / MAX_SHARE))

    # Rank windows by price (best first); keep the top few so the plan can
    # always sum to 100% without any single window breaching the cap.
    order = np.argsort(-prices)
    keep = order[:max(MIN_WINDOWS, min(n, 5))]   # keep 3-5 best windows

    kept_prices = prices[keep]
    base = kept_prices - kept_prices.min() + 1e-6
    w = base ** TILT
    w = w / w.sum()

    # Enforce the per-window cap while keeping the total at exactly 1.0.
    for _ in range(50):
        over = w > MAX_SHARE
        if not over.any():
            break
        excess = (w[over] - MAX_SHARE).sum()
        w[over] = MAX_SHARE
        under = ~over
        if under.any() and w[under].sum() > 0:
            w[under] += excess * w[under] / w[under].sum()
        else:
            # Everything is at the cap; distribute leftover evenly.
            w += (1.0 - w.sum()) / len(w)
            break
    w = w / w.sum()   # final guarantee: sums to exactly 1.0

    # Build full-length weight vector aligned to candidates.
    weights = np.zeros(n)
    for idx, wt in zip(keep, w):
        weights[idx] = wt

    batch_rows, blended_terms = [], 0.0
    for c, w in zip(candidates, weights):
        if w < 0.01:          # hide anything under 1% (keeps the table clean)
            continue
        acres = area * w
        hd = c["date"] + pd.Timedelta(
            days=r_days if c["use"] == "ripe" else g_days)
        batch_rows.append({
            "Allocation": f"{w*100:.0f}%",
            "Acres": round(acres, 2),
            "Induce on": c["date"].date().isoformat(),
            "Sell as": c["use"],
            "Harvest ~": hd.date().isoformat(),
            "Exp. price": f"Rs {c['price']}",
        })
        blended_terms += w * c["price"]

    blended = float(blended_terms)
    # Sort rows biggest allocation first.
    batch_rows = sorted(batch_rows, key=lambda r: -float(r["Allocation"][:-1]))
    plan_stag = {
        "name": "Optimized staggered plan (profit-tilted allocation)",
        "desc": "Allocates MORE of your crop to the higher-forecast induction "
                f"windows and less to weaker ones. Blended expected price "
                f"~Rs {round(blended,1)}/kg (capped at {int(MAX_SHARE*100)}% per "
                "window so no single forecast dominates).",
        "expected_profit": round(profit(blended, total_kg)),
        "risk": "Profit-tilted but capped — leans into the best windows while "
                "still spreading enough to survive a bad forecast.",
        "batches": batch_rows,
    }

    scan = []
    for offset in range(0, 61, 5):
        bd = plant_date + pd.Timedelta(days=offset)
        rf = forecast(models, "ripe", bd + pd.Timedelta(days=r_days))
        scan.append((bd, rf["mid"]))
    best_bd, best_price = max(scan, key=lambda x: x[1])
    plan_best = {
        "name": "Best-timing plan",
        "desc": f"Of the next 60 days, inducing around {best_bd.date()} "
                f"targets the highest expected ripe price (~Rs {best_price}/kg).",
        "expected_profit": round(profit(best_price, total_kg)),
        "scan": [(d.date().isoformat(), p) for d, p in scan],
    }

    # ---- SPLIT-START plan: farmer-anchored, chooses 1-4 batches ----------
    # First batch ALWAYS on the farmer's chosen date. The system searches
    # over number of batches (1-4), gap (<=15 days), and allocation, then
    # picks the best RISK-ADJUSTED plan. Design intent:
    #   * PREFER FEWER batches — only add one when it CLEARLY helps.
    #   * STAY NEAR the farmer's start date — don't chase the upward trend
    #     into far windows for a marginal gain.
    # We enforce this with (a) a meaningful per-batch penalty and (b) an
    # anchor penalty that discourages leaning weight into far-future batches.
    def price_on(date):
        rf = forecast(models, "ripe", date + pd.Timedelta(days=r_days))
        gf = forecast(models, "green", date + pd.Timedelta(days=g_days))
        use = "ripe" if rf["mid"] > gf["mid"] else "green"
        return max(rf["mid"], gf["mid"]), use

    RISK_AVERSION = 0.12     # value of spreading risk across windows
    BATCH_PENALTY = 0.04     # cost per EXTRA batch (prefer fewer)
    ANCHOR_PENALTY = 0.03    # cost per 10 days of average delay from start date

    best = None
    for n_batches in [1, 2, 3, 4]:
        for gap in range(5, 16, 5):                 # 5, 10, 15 day gaps
            dates = [plant_date + pd.Timedelta(days=gap * i)
                     for i in range(n_batches)]
            prices_uses = [price_on(d) for d in dates]
            prices = [pu[0] for pu in prices_uses]

            if n_batches == 1:
                allocs = np.array([1.0])
            else:
                # Keep allocations fairly balanced (spreading is for safety,
                # not for chasing the highest window). Only a mild tilt.
                pr = np.array(prices)
                w = pr - pr.min() + 1.0
                equal = np.ones(n_batches) / n_batches
                tilt = w / w.sum()
                allocs = 0.7 * equal + 0.3 * tilt   # mostly equal
                allocs = allocs / allocs.sum()

            blended_price = float(np.dot(allocs, prices))
            exp_profit = profit(blended_price, total_kg)

            # Risk bonus: more even spread = safer.
            evenness = (1.0 - float(np.max(allocs))) if n_batches > 1 else 0.0
            risk_bonus = RISK_AVERSION * evenness
            # Batch cost: prefer fewer.
            batch_cost = BATCH_PENALTY * (n_batches - 1)
            # Anchor cost: penalize average delay from the farmer's date.
            avg_delay_days = float(np.dot(allocs, [gap * i for i in range(n_batches)]))
            anchor_cost = ANCHOR_PENALTY * (avg_delay_days / 10.0)

            score = exp_profit * (1 + risk_bonus - batch_cost - anchor_cost)
            if best is None or score > best["score"]:
                best = {"score": score, "n": n_batches, "gap": gap,
                        "dates": dates, "prices_uses": prices_uses,
                        "allocs": allocs, "blended": blended_price,
                        "exp_profit": exp_profit}

    split_rows = []
    for i, (d, (price, use), a) in enumerate(zip(
            best["dates"], best["prices_uses"], best["allocs"])):
        hd = d + pd.Timedelta(days=r_days if use == "ripe" else g_days)
        split_rows.append({
            "Batch": f"{i+1} ({round(a*100)}%)",
            "Acres": round(area * a, 2),
            "Induce on": d.date().isoformat(),
            "Sell as": use,
            "Harvest ~": hd.date().isoformat(),
            "Exp. price": f"Rs {round(price,1)}",
        })

    if best["n"] == 1:
        split_desc = ("The system found that a SINGLE batch on your chosen "
                      "date is best here — the forecast is stable enough that "
                      "splitting would not meaningfully reduce risk.")
    else:
        split_desc = (f"Start on YOUR chosen date. The system found that "
                      f"{best['n']} batches, {best['gap']} days apart, give the "
                      f"best balance of profit and safety. Blended expected "
                      f"price ~Rs {round(best['blended'],1)}/kg. Spreading "
                      f"across {best['n']} market windows means a price drop in "
                      f"any one window affects only part of your harvest.")

    plan_split = {
        "name": "Split-start plan (starts on your date, optimized batches)",
        "desc": split_desc,
        "expected_profit": round(best["exp_profit"]),
        "risk": (f"Exposure spread across {best['n']} windows."
                 if best["n"] > 1 else "Concentrated in one window."),
        "batches": split_rows,
    }

    return {"single": plan_single, "split": plan_split, "staggered": plan_stag,
            "best_timing": plan_best, "total_kg": total_kg}


if __name__ == "__main__":
    df = load_all()
    models = train(df)
    print("Backtest MAE:  green Rs", models["green"]["mae"],
          "| ripe Rs", models["ripe"]["mae"])
    p = planning_proposals(models, "2026-07-20", "normal", 5, 20000, 150000)
    print("\nSINGLE:", p["single"]["desc"], "| profit", p["single"]["expected_profit"])
    print("\nSTAGGERED:", p["staggered"]["desc"])
    for b in p["staggered"]["batches"]:
        print("  ", b)
    print("\nBEST TIMING:", p["best_timing"]["desc"])
