import numpy as np
import pandas as pd

rng = np.random.default_rng(21)

start = pd.Timestamp("2023-01-01")
end = pd.Timestamp("2025-12-31")
dates = pd.date_range(start, end, freq="D")
n = len(dates)
t = np.arange(n)

# Trend: gradual growth
trend = 500 + 0.35 * t

# Yearly seasonality (higher in Nov/Dec, dip in Feb)
day_of_year = dates.dayofyear.values
yearly_season = 120 * np.sin(2 * np.pi * (day_of_year - 60) / 365.25)

# Weekly seasonality (weekends lower for B2B-style sales)
weekday = dates.dayofweek.values
weekly_season = np.where(weekday >= 5, -80, 20)

# Holiday boost late Nov / December
month = dates.month.values
holiday_boost = np.where((month == 11) & (dates.day.values >= 20), 150, 0) + np.where(month == 12, 130, 0)

# Random noise
noise = rng.normal(0, 45, n)

# A few missing-data / outlier gaps to require cleaning
sales = trend + yearly_season + weekly_season + holiday_boost + noise
sales = np.clip(sales, 50, None)

df = pd.DataFrame({"Date": dates, "DailySales": sales.round(2)})

# Inject some realistic data quality issues for the "preprocessing" step
missing_idx = rng.choice(n, size=15, replace=False)
df.loc[missing_idx, "DailySales"] = np.nan

outlier_idx = rng.choice(n, size=8, replace=False)
df.loc[outlier_idx, "DailySales"] = df.loc[outlier_idx, "DailySales"] * rng.uniform(3, 4, size=8)

df.to_csv("historical_sales_raw.csv", index=False)
print(df.shape)
print(df.head())
print("Missing values:", df["DailySales"].isna().sum())
