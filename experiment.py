"""
Experiment: does each factor group actually improve accuracy?
We add feature groups one at a time and measure walk-forward backtest MAE.
"""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from data_loader import build_feature_table

df = build_feature_table()

# Feature groups
BASE = ["sin_doy", "cos_doy", "t", "month"]                 # date only (old model)
WEATHER = ["rain_7d", "rain_30d", "temp_30d", "humidity_pct"]
FESTIVAL = ["days_to_major_festival", "days_to_any_festival", "festival_soon"]
FUEL = ["diesel_30d"]

def backtest(features, target_col, n_folds=5):
    """Expanding-window walk-forward backtest. Returns average MAE."""
    d = df.dropna(subset=features + [target_col]).reset_index(drop=True)
    X = d[features].values
    y = d[target_col].values
    n = len(d)
    maes = []
    # Expanding window: train on growing past, test on next chunk
    for k in range(1, n_folds + 1):
        train_end = int(n * k / (n_folds + 1))
        test_end = int(n * (k + 1) / (n_folds + 1))
        if test_end <= train_end:
            continue
        m = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                                      learning_rate=0.05, random_state=42)
        m.fit(X[:train_end], y[:train_end])
        pred = m.predict(X[train_end:test_end])
        maes.append(mean_absolute_error(y[train_end:test_end], pred))
    return np.mean(maes)

configs = {
    "BASE (date only)":            BASE,
    "BASE + WEATHER":              BASE + WEATHER,
    "BASE + FESTIVAL":             BASE + FESTIVAL,
    "BASE + FUEL":                 BASE + FUEL,
    "BASE + WEATHER + FESTIVAL":   BASE + WEATHER + FESTIVAL,
    "ALL FACTORS":                 BASE + WEATHER + FESTIVAL + FUEL,
}

for target, label in [("Green Price", "GREEN"), ("Ripe Price", "RIPE")]:
    print(f"\n===== {label} PINEAPPLE — walk-forward MAE (lower = better) =====")
    base_mae = None
    for name, feats in configs.items():
        mae = backtest(feats, target)
        if base_mae is None:
            base_mae = mae
        delta = mae - base_mae
        arrow = "improves" if delta < -0.05 else ("worse" if delta > 0.05 else "~same")
        print(f"  {name:32s} MAE Rs {mae:5.2f}/kg   ({arrow})")
