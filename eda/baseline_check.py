"""
Is the model better than a naive guess?
Run from the project root:   python eda/baseline_check.py

Uses the SAME expanding-window walk-forward folds as experiment.py and compares
the Gradient Boosting model (date-only features) with two naive baselines:
  1. train mean       - always predict the average price seen so far
  2. seasonal naive   - predict the price on the same day one year earlier
A forecasting model is only useful if it beats these.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_loader import build_feature_table  # noqa: E402

df = build_feature_table()
BASE = ["sin_doy", "cos_doy", "t", "month"]
N_FOLDS = 5

out = []
for target in ["Green Price", "Ripe Price"]:
    d = df.reset_index(drop=True)
    y = d[target].values
    X = d[BASE].values
    n = len(d)
    res = {"mean": [], "seasonal_naive": [], "gb_base": []}
    for k in range(1, N_FOLDS + 1):
        tr_end = int(n * k / (N_FOLDS + 1))
        te_end = int(n * (k + 1) / (N_FOLDS + 1))
        if te_end <= tr_end:
            continue
        y_te = y[tr_end:te_end]

        res["mean"].append(mean_absolute_error(y_te, np.full(len(y_te), y[:tr_end].mean())))

        # same day one year earlier (only possible once a year of history exists)
        idx = np.arange(tr_end, te_end) - 365
        if idx.min() >= 0:
            res["seasonal_naive"].append(mean_absolute_error(y_te, y[idx]))

        m = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                      learning_rate=0.05, random_state=42)
        m.fit(X[:tr_end], y[:tr_end])
        res["gb_base"].append(mean_absolute_error(y_te, m.predict(X[tr_end:te_end])))

    out.append(f"\n===== {target}: walk-forward MAE (Rs/kg, lower = better) =====")
    out.append(f"  average price level in data      : Rs {y.mean():.1f}/kg")
    out.append(f"  naive: train mean                : Rs {np.mean(res['mean']):.2f}")
    out.append(f"  naive: same day last year        : Rs {np.mean(res['seasonal_naive']):.2f}"
               f"   (folds with >=1 year of history: {len(res['seasonal_naive'])})")
    out.append(f"  Gradient Boosting, date-only     : Rs {np.mean(res['gb_base']):.2f}")

text = "\n".join(out)
print(text)
with open(os.path.join(ROOT, "eda", "baseline_summary.txt"), "w") as fh:
    fh.write(text + "\n")
