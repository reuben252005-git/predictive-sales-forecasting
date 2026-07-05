import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json

df = pd.read_csv("historical_sales_clean.csv", parse_dates=["Date"])

features = ["TimeIndex","DayOfWeek","IsWeekend","MonthSin","MonthCos","DoySin","DoyCos"]
X = df[features]
y = df["DailySales"]

# Time-based train/test split (last 90 days as test set - no shuffling, respects temporal order)
split_idx = len(df) - 90
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
dates_test = df["Date"].iloc[split_idx:]

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
}

results = {}
predictions = {"Date": dates_test.values, "Actual": y_test.values}

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    predictions[name] = preds
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mape = np.mean(np.abs((y_test.values - preds) / y_test.values)) * 100
    r2 = r2_score(y_test, preds)
    results[name] = {"MAE": round(mae,2), "RMSE": round(rmse,2), "MAPE": round(mape,2), "R2": round(r2,4)}
    print(name, results[name])

pred_df = pd.DataFrame(predictions)
pred_df.to_csv("regression_test_predictions.csv", index=False)

with open("regression_metrics.json", "w") as f:
    json.dump(results, f, indent=2)

# Refit best model (Random Forest typically) on FULL data, forecast next 90 days
best_name = min(results, key=lambda k: results[k]["RMSE"])
print("Best regression model:", best_name)

best_model = models[best_name]
best_model.fit(X, y)

future_dates = pd.date_range(df["Date"].max() + pd.Timedelta(days=1), periods=90, freq="D")
future_df = pd.DataFrame({"Date": future_dates})
future_df["TimeIndex"] = (future_df["Date"] - df["Date"].min()).dt.days
future_df["DayOfWeek"] = future_df["Date"].dt.dayofweek
future_df["IsWeekend"] = (future_df["DayOfWeek"] >= 5).astype(int)
future_df["Month"] = future_df["Date"].dt.month
future_df["DayOfYear"] = future_df["Date"].dt.dayofyear
future_df["MonthSin"] = np.sin(2*np.pi*future_df["Month"]/12)
future_df["MonthCos"] = np.cos(2*np.pi*future_df["Month"]/12)
future_df["DoySin"] = np.sin(2*np.pi*future_df["DayOfYear"]/365.25)
future_df["DoyCos"] = np.cos(2*np.pi*future_df["DayOfYear"]/365.25)

future_df["ForecastSales"] = best_model.predict(future_df[features])
future_df[["Date","ForecastSales"]].to_csv("regression_future_forecast.csv", index=False)

with open("best_regression_model.json","w") as f:
    json.dump({"best_model": best_name}, f)

print(future_df[["Date","ForecastSales"]].head())
