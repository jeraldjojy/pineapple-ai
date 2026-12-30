# PineappleAI - Report and Viva Notes

Everything below is taken from the code in this repo (`data_loader.py`, `engine.py`,
`experiment.py`) and from the scripts in `eda/`. Numbers were produced by running them.

To reproduce:

```
python eda/run_eda.py          # charts in eda/charts/, summary in eda/eda_summary.txt
python eda/baseline_check.py   # naive-baseline comparison, eda/baseline_summary.txt
python experiment.py           # which factor groups help
python engine.py               # backtest MAE + sample planning output
```

---

## 1. Specific inputs and output

**Output**

- Forecast price (Rs/kg) for a chosen future date, for two tracks: **Green** and **Ripe**.
- For each: a median forecast, a low-high range (10th and 90th percentile), a confidence
  score, and a Low/Medium/High risk level.
- A planning layer on top: single-batch, staggered, split-start and best-timing plans, each
  with expected profit.
- Special Grade Green is in the dataset but is not modelled (correlation with Green = 0.998).

**Model inputs**

| Group | Features | Used by |
|---|---|---|
| Date / season | `sin_doy`, `cos_doy` (day of year), `t` (days since first record), `month` | Green, Ripe |
| Weather | `rain_7d`, `rain_30d`, `temp_30d`, `humidity_pct` | Green only |
| Festival | `days_to_major_festival`, `days_to_any_festival`, `festival_soon` (major festival within 15 days) | Green, Ripe |
| Fuel | `diesel_30d` (30-day mean of Chennai diesel price, a South-India transport-cost proxy) | Green, Ripe |

Weather is dropped for Ripe because it made the walk-forward error worse (see section 4).

**Planning inputs (from the user in the app)**: planting/induction date, season (normal or
summer), area in acres, yield per acre, cost per acre. Growth periods used: normal 115 days
(green) and 123 days (ripe); summer 135 and 143 days.

---

## 2. Methodology

1. **Merge** four datasets by date into one daily table (`data_loader.py`).
2. **Engineer features**: cyclic day-of-year encoding, rolling weather and fuel means
   (past values only, so no future leakage), days until the next festival (capped at 120).
3. **Model**: scikit-learn `GradientBoostingRegressor`. Three quantile models per track
   (alpha 0.10, 0.50, 0.90) give the low / median / high forecast.
4. **Forecast a future date**: the features for that date are built from the average value
   of each feature on the same day of year in the historical data (`_seasonal_lookup`).
5. **Risk and recommendation**: rule-based, from the width of the forecast range and the
   forecast versus the historical average. Green vs ripe advice comes from comparing the
   two forecasts (10% margin).
6. **Planning engine**: scans induction dates, converts each to a harvest date using the
   growth period, and compares plans by expected profit with a penalty for extra batches
   and for delaying away from the farmer's chosen date.
7. **Validation**: `experiment.py` does an expanding-window walk-forward backtest
   (5 folds, train on the past, test on the next block, never shuffled) and adds one
   feature group at a time.

Why gradient boosting and not Prophet / SARIMA / LSTM: it handles mixed numeric features
(weather, fuel, festival distance) in one model and gives quantile (range) forecasts
directly. Note that the abstract in the project docs mentions Random Forest, XGBoost, LSTM,
Flask and SQLite; the code uses Gradient Boosting and Streamlit with no database.
**Make the abstract and the code say the same thing before the viva.**

---

## 3. Dataset

| Dataset | File | Size / period | Notes |
|---|---|---|---|
| Vazhakulam wholesale prices | `pineapple_prices.xlsx` | 1,827 daily rows, 2021-07-02 to 2026-07-02 | Special Grade Green, Green, Ripe (Rs/kg). No missing days, duplicates or nulls |
| Weather | `weather.csv` | 1,825 days per location, 2021-07-11 to 2026-07-09 | Temperature (mean/max/min), rainfall, humidity. File holds 3 locations: Ernakulam, Kottayam, Pathanamthitta |
| Festival calendar | `calendar.xlsx` | Kerala rows of the festival sheet | "Major" = Onam, Vishu, Ramzan/Eid, Bakrid, Christmas, Easter |
| Fuel | `fuel.xlsx` | Sheet "Metro Daily Reference 2021-26" | Chennai diesel column, forward-filled onto the price dates |

Price statistics (Rs/kg): Green mean 36.2, Ripe mean 40.4, Ripe range 14 to 67.

Weather starts on 2021-07-11, so the first 9 price days use back-filled values.

---

## 4. Results

**Walk-forward MAE by feature group** (`experiment.py`, Rs/kg, lower is better)

| Feature set | Green | Ripe |
|---|---|---|
| Date only | 9.09 | 11.29 |
| + Weather | 8.91 | 11.60 |
| + Festival | 8.77 | 11.21 |
| + Fuel | 8.53 | 10.62 |
| + Weather + Festival | 8.79 | 11.62 |
| All factors | 8.80 | 11.26 |

**Against naive baselines** (`eda/baseline_check.py`, same folds)

| Predictor | Green | Ripe |
|---|---|---|
| Train mean | 9.09 | 10.88 |
| Same day last year | 9.86 | 11.57 |
| Gradient Boosting, date only | 9.09 | 11.29 |
| Gradient Boosting, best feature set (fuel added) | 8.53 | 10.62 |

**Engine backtest** (`engine.py`, single 80/20 split): Green MAE Rs 11.2, Ripe MAE Rs 10.1.

**EDA findings** (`eda/eda_summary.txt`)

- No strong long-term trend; prices swing roughly 15 to 70 Rs/kg.
- Seasonality explains about a third of weekly price variance (Green 35%, Ripe 33%).
  The residual is the largest part (Green 37%, Ripe 46%).
- Rolling mean and spread both drift, so the raw series is not stationary.
- Autocorrelation at the harvest horizon is weak: lag 90 is +0.29 (Green) and +0.25 (Ripe),
  lag 120 is near zero (+0.07 and +0.01). There is a bump near one year (+0.21 to +0.23).
- Ripe and Green are correlated at 0.86; the two green grades at 0.998.

---

## 5. Known limitations - be ready for these

1. **Future weather, fuel and festival values are seasonal averages.** For a date in the
   future the model cannot know the real weather, so it receives the historical average for
   that day of year. In the live forecast these features therefore carry little information
   beyond the season. `experiment.py` uses the real values for each day, so it measures how
   much these factors explain price, which is a different question from how well the app
   forecasts months ahead.
2. **Only one of the three weather locations is used.** `weather.csv` has Ernakulam,
   Kottayam and Pathanamthitta, but `build_feature_table()` calls
   `drop_duplicates(subset="Date")`, which keeps only the first row per date (Ernakulam).
   Averaging the three locations per date would use the whole cultivation belt.
3. **Gains over a naive guess are small.** MAE is about Rs 9 to 11/kg on an average price
   of Rs 36 to 40/kg, roughly 25 to 30% error. The date-only model does not beat the
   train-mean predictor in walk-forward testing (Ripe 11.29 vs 10.88). The best feature set
   improves on the train mean by about 6% (Green) and 2% (Ripe). Differences between
   feature sets are a few tenths of a rupee, which may be within noise.
4. **Fuel may be acting as a time trend.** Diesel price rises over the period, so its gain
   could reflect trend rather than transport cost. This is a hypothesis, not tested.
5. **The price range is not validated.** The low/high quantile models are fitted on all
   data, so the range is in-sample. The "confidence" score is derived from range width and
   is not a calibrated probability.
6. **Inconsistent settings.** `engine.py` uses 900 trees at depth 12; `experiment.py` uses
   300 trees at depth 3. The engine's MAE is from one 80/20 split, not walk-forward.
7. **Trend feature `t`.** Tree models cannot extrapolate, so for dates after the data ends
   the model effectively treats the trend as flat.
8. **Profit numbers** depend on the yield and cost the user types in; they are not
   validated against real farm accounts.
9. **Not tested here:** the README states the manual price file was cross-validated at 98%+
   against an API. That check is not in this repo, so keep the evidence ready if asked.

---

## 6. Short answers for the viva

**Why forecast months ahead instead of tomorrow's price?** A farmer decides when to induce
flowering 115 to 143 days before harvest, so a next-day price does not help that decision.

**Why does the app give a range?** Autocorrelation at 90 to 120 days is weak and about
40% of price variance is unexplained noise, so a single number would suggest false
precision.

**Why is demand not modelled directly?** About 80% of sales leave Kerala to many states and
there is no public state-wise shipment data. Festival timing and season are used as demand
proxies, and the price history already contains past demand effects.

**Why Vazhakulam only?** It is the main wholesale hub, and the price file is for that market.
