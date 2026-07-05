import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import json
import warnings
warnings.filterwarnings("ignore")

monthly = pd.read_csv("monthly_sales.csv", parse_dates=["Date"])
monthly = monthly.set_index("Date")["MonthlySales"]

# Train/test split: last 6 months as holdout
test_size = 6
train, test = monthly.iloc[:-test_size], monthly.iloc[-test_size:]

# SARIMA(p,d,q)(P,D,Q,s) - s=12 for yearly seasonality in monthly data
model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12),
                 enforce_stationarity=False, enforce_invertibility=False)
fit = model.fit(disp=False)

# Forecast over the test period for validation
forecast_test = fit.get_forecast(steps=test_size)
pred_mean = forecast_test.predicted_mean
conf_int = forecast_test.conf_int(alpha=0.2)

mae = mean_absolute_error(test, pred_mean)
rmse = np.sqrt(mean_squared_error(test, pred_mean))
mape = np.mean(np.abs((test.values - pred_mean.values) / test.values)) * 100

metrics = {"MAE": round(mae,2), "RMSE": round(rmse,2), "MAPE": round(mape,2), "AIC": round(fit.aic,2)}
print("SARIMA validation metrics:", metrics)

val_df = pd.DataFrame({
    "Date": test.index,
    "Actual": test.values,
    "Forecast": pred_mean.values,
    "LowerCI": conf_int.iloc[:,0].values,
    "UpperCI": conf_int.iloc[:,1].values,
})
val_df.to_csv("sarima_validation.csv", index=False)

# Refit on FULL monthly series, forecast next 12 months
full_model = SARIMAX(monthly, order=(1,1,1), seasonal_order=(1,1,1,12),
                      enforce_stationarity=False, enforce_invertibility=False)
full_fit = full_model.fit(disp=False)

future_steps = 12
future_forecast = full_fit.get_forecast(steps=future_steps)
future_mean = future_forecast.predicted_mean
future_ci = future_forecast.conf_int(alpha=0.2)

future_dates = pd.date_range(monthly.index.max() + pd.offsets.MonthBegin(1), periods=future_steps, freq="MS")
future_df = pd.DataFrame({
    "Date": future_dates,
    "ForecastSales": future_mean.values,
    "LowerCI": future_ci.iloc[:,0].values,
    "UpperCI": future_ci.iloc[:,1].values,
})
future_df.to_csv("sarima_future_forecast.csv", index=False)

with open("sarima_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(future_df)
