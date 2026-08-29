"""
PineappleAI - Data Loader & Feature Builder
Merges 4 real datasets (prices, weather, festivals, fuel) into one table.
"""
import numpy as np
import pandas as pd


def load_prices(path="pineapple_prices.xlsx"):
    df = pd.read_excel(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df.sort_values("Date").reset_index(drop=True)


def load_weather(path="weather.csv"):
    w = pd.read_csv(path)
    # date is like 20210711 -> parse
    w["Date"] = pd.to_datetime(w["date"].astype(str), format="%Y%m%d")
    w = w[["Date", "temp_mean_c", "rainfall_mm", "humidity_pct"]]
    return w.sort_values("Date").reset_index(drop=True)


def load_fuel(path="fuel.xlsx"):
    f = pd.read_excel(path, sheet_name="Metro Daily Reference 2021-26")
    f["Date"] = pd.to_datetime(f["Date"])
    # Chennai diesel = honest South-India transport-cost proxy
    f = f[["Date", "Chennai Diesel"]].rename(columns={"Chennai Diesel": "diesel"})
    return f.sort_values("Date").reset_index(drop=True)


def load_festivals(path="calendar.xlsx"):
    c = pd.read_excel(path, sheet_name="Festival & Holiday Calendar")
    c = c[c["State"] == "Kerala"].copy()
    c["fdate"] = pd.to_datetime(c["Date"], format="%d-%m-%Y", errors="coerce")
    c = c.dropna(subset=["fdate"])
    # Major demand-driving festivals for pineapple in Kerala
    major_kw = ["Onam", "Thiruvonam", "Vishu", "Ramzan", "Id-ul-Fitr",
                "Bakrid", "Christmas", "Easter"]
    c["is_major"] = c["Festival / Holiday"].str.contains(
        "|".join(major_kw), case=False, na=False)
    return c[["fdate", "Festival / Holiday", "is_major"]].reset_index(drop=True)


def _days_to_next_festival(date, fest_dates):
    """Days until the next festival on/after `date` (capped at 120)."""
    future = fest_dates[fest_dates >= date]
    if len(future) == 0:
        return 120
    return min((future.min() - date).days, 120)


def build_feature_table():
    """Merge everything into one daily table with engineered features."""
    prices = load_prices().drop_duplicates(subset="Date")
    weather = load_weather().drop_duplicates(subset="Date")
    fuel = load_fuel().drop_duplicates(subset="Date")
    fests = load_festivals()

    df = prices.copy()

    # ---- merge weather (forward/back fill small gaps) ----
    df = pd.merge(df, weather, on="Date", how="left")
    for col in ["temp_mean_c", "rainfall_mm", "humidity_pct"]:
        df[col] = df[col].ffill().bfill()

    # ---- merge fuel ----
    df = pd.merge(df, fuel, on="Date", how="left")
    df["diesel"] = df["diesel"].ffill().bfill()

    # ---- festival features ----
    major_dates = pd.Series(sorted(fests[fests["is_major"]]["fdate"].values))
    all_dates = pd.Series(sorted(fests["fdate"].values))
    df["days_to_major_festival"] = df["Date"].apply(
        lambda d: _days_to_next_festival(d, major_dates))
    df["days_to_any_festival"] = df["Date"].apply(
        lambda d: _days_to_next_festival(d, all_dates))
    # Flag: is a major festival within the next 15 days?
    df["festival_soon"] = (df["days_to_major_festival"] <= 15).astype(int)

    # ---- weather trend features (rolling, no future leakage) ----
    df["rain_7d"] = df["rainfall_mm"].rolling(7, min_periods=1).mean()
    df["rain_30d"] = df["rainfall_mm"].rolling(30, min_periods=1).mean()
    df["temp_30d"] = df["temp_mean_c"].rolling(30, min_periods=1).mean()

    # ---- fuel trend ----
    df["diesel_30d"] = df["diesel"].rolling(30, min_periods=1).mean()

    # ---- date/seasonal features ----
    df["dayofyear"] = df["Date"].dt.dayofyear
    df["month"] = df["Date"].dt.month
    df["sin_doy"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["t"] = (df["Date"] - df["Date"].min()).dt.days

    return df


if __name__ == "__main__":
    df = build_feature_table()
    print("Merged table:", df.shape)
    print("Columns:", list(df.columns))
    print()
    print(df[["Date", "Green Price", "Ripe Price", "rainfall_mm",
              "temp_mean_c", "diesel", "days_to_major_festival",
              "festival_soon"]].head(10).to_string(index=False))
    print()
    print("Missing values:", df.isnull().sum().sum())
