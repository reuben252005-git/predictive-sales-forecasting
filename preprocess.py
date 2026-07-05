import pandas as pd
import numpy as np

df = pd.read_csv("historical_sales_raw.csv", parse_dates=["Date"])
df = df.sort_values("Date").reset_index(drop=True)

report = {}
report["total_rows"] = len(df)
report["missing_before"] = int(df["DailySales"].isna().sum())

# 1. Detect outliers using IQR method
Q1 = df["DailySales"].quantile(0.25)
Q3 = df["DailySales"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outlier_mask = (df["DailySales"] < lower) | (df["DailySales"] > upper)
report["outliers_detected"] = int(outlier_mask.sum())
report["outlier_bounds"] = [round(lower, 2), round(upper, 2)]

# Cap outliers rather than drop, to preserve continuous daily series
df.loc[outlier_mask, "DailySales"] = np.nan  # treat as missing, then interpolate along with true missing values

# 2. Fill missing values via time-based interpolation
df["DailySales"] = df["DailySales"].interpolate(method="linear", limit_direction="both")
report["missing_after_cleaning"] = int(df["DailySales"].isna().sum())

# 3. Feature engineering for regression model
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["DayOfWeek"] = df["Date"].dt.dayofweek
df["DayOfYear"] = df["Date"].dt.dayofyear
df["TimeIndex"] = (df["Date"] - df["Date"].min()).dt.days
df["IsWeekend"] = (df["DayOfWeek"] >= 5).astype(int)
df["MonthSin"] = np.sin(2*np.pi*df["Month"]/12)
df["MonthCos"] = np.cos(2*np.pi*df["Month"]/12)
df["DoySin"] = np.sin(2*np.pi*df["DayOfYear"]/365.25)
df["DoyCos"] = np.cos(2*np.pi*df["DayOfYear"]/365.25)

# 4. Aggregate to weekly and monthly views (useful for reporting & smoother modeling)
weekly = df.set_index("Date")["DailySales"].resample("W").mean().reset_index().rename(columns={"DailySales":"AvgWeeklySales"})
monthly = df.set_index("Date")["DailySales"].resample("MS").sum().reset_index().rename(columns={"DailySales":"MonthlySales"})

df.to_csv("historical_sales_clean.csv", index=False)
weekly.to_csv("weekly_sales.csv", index=False)
monthly.to_csv("monthly_sales.csv", index=False)

import json
with open("preprocessing_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(json.dumps(report, indent=2))
print("\nMonthly series length:", len(monthly))
