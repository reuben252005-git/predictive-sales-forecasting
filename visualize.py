import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

plt.rcParams.update({"font.family":"DejaVu Sans"})
NAVY="#1F2A44"; BLUE="#2F5597"; GREEN="#2E8B57"; ORANGE="#D9822B"; RED="#C0392B"; GREY="#808080"

raw = pd.read_csv("historical_sales_raw.csv", parse_dates=["Date"])
clean = pd.read_csv("historical_sales_clean.csv", parse_dates=["Date"])
monthly = pd.read_csv("monthly_sales.csv", parse_dates=["Date"])
reg_preds = pd.read_csv("regression_test_predictions.csv", parse_dates=["Date"])
reg_future = pd.read_csv("regression_future_forecast.csv", parse_dates=["Date"])
sarima_val = pd.read_csv("sarima_validation.csv", parse_dates=["Date"])
sarima_future = pd.read_csv("sarima_future_forecast.csv", parse_dates=["Date"])

# 1. Before/after cleaning comparison
fig, axes = plt.subplots(2, 1, figsize=(11,7), sharex=True)
axes[0].plot(raw["Date"], raw["DailySales"], color=RED, linewidth=0.8)
axes[0].set_title("Raw Historical Data (with missing values & outliers)", fontsize=12, fontweight="bold")
axes[0].set_ylabel("Daily Sales ($)")
axes[1].plot(clean["Date"], clean["DailySales"], color=GREEN, linewidth=0.8)
axes[1].set_title("Cleaned Data (interpolated & outliers capped)", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Daily Sales ($)")
fig.tight_layout()
fig.savefig("chart_data_cleaning.png", dpi=150)
plt.close(fig)

# 2. Monthly sales trend with 3-year history
fig, ax = plt.subplots(figsize=(11,5.5))
ax.plot(monthly["Date"], monthly["MonthlySales"], marker="o", color=BLUE, linewidth=2)
ax.set_title("Historical Monthly Sales Trend (2023–2025)", fontsize=13, fontweight="bold")
ax.set_ylabel("Monthly Sales ($)")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("chart_monthly_trend.png", dpi=150)
plt.close(fig)

# 3. Regression model: actual vs predicted (test period)
fig, ax = plt.subplots(figsize=(11,5.5))
ax.plot(reg_preds["Date"], reg_preds["Actual"], label="Actual", color=NAVY, linewidth=1.8)
ax.plot(reg_preds["Date"], reg_preds["Linear Regression"], label="Linear Regression", color=ORANGE, linewidth=1.4, linestyle="--")
ax.plot(reg_preds["Date"], reg_preds["Random Forest"], label="Random Forest", color=GREEN, linewidth=1.4, linestyle="--")
ax.set_title("Daily Sales: Actual vs Predicted (Last 90 Days, Holdout Test)", fontsize=13, fontweight="bold")
ax.set_ylabel("Daily Sales ($)")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("chart_regression_validation.png", dpi=150)
plt.close(fig)

# 4. SARIMA validation: actual vs forecast with CI
fig, ax = plt.subplots(figsize=(10,5.5))
ax.plot(monthly["Date"], monthly["MonthlySales"], label="Historical", color=NAVY, linewidth=1.8)
ax.plot(sarima_val["Date"], sarima_val["Forecast"], label="SARIMA Forecast (holdout)", color=ORANGE, marker="o", linewidth=2)
ax.fill_between(sarima_val["Date"], sarima_val["LowerCI"], sarima_val["UpperCI"], color=ORANGE, alpha=0.2, label="80% Confidence Interval")
ax.plot(sarima_val["Date"], sarima_val["Actual"], label="Actual (holdout)", color=GREEN, marker="s", linewidth=2)
ax.set_title("SARIMA Model Validation: Last 6 Months Held Out", fontsize=13, fontweight="bold")
ax.set_ylabel("Monthly Sales ($)")
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("chart_sarima_validation.png", dpi=150)
plt.close(fig)

# 5. Full forecast: historical + 12-month future forecast with CI
fig, ax = plt.subplots(figsize=(11,5.5))
ax.plot(monthly["Date"], monthly["MonthlySales"], label="Historical Monthly Sales", color=NAVY, linewidth=2)
ax.plot(sarima_future["Date"], sarima_future["ForecastSales"], label="12-Month Forecast", color=RED, linewidth=2, marker="o")
ax.fill_between(sarima_future["Date"], sarima_future["LowerCI"], sarima_future["UpperCI"], color=RED, alpha=0.15, label="80% Confidence Interval")
ax.axvline(monthly["Date"].max(), color="grey", linestyle=":", alpha=0.7)
ax.set_title("Sales Forecast: Next 12 Months (SARIMA)", fontsize=13, fontweight="bold")
ax.set_ylabel("Monthly Sales ($)")
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("chart_full_forecast.png", dpi=150)
plt.close(fig)

# 6. Model comparison bar chart (metrics)
import json
with open("regression_metrics.json") as f: reg_m = json.load(f)
with open("sarima_metrics.json") as f: sar_m = json.load(f)

models = ["Linear Regression\n(daily)", "Random Forest\n(daily)", "SARIMA\n(monthly)"]
mape_vals = [reg_m["Linear Regression"]["MAPE"], reg_m["Random Forest"]["MAPE"], sar_m["MAPE"]]
fig, ax = plt.subplots(figsize=(7,5))
bars = ax.bar(models, mape_vals, color=[ORANGE, GREEN, BLUE])
for b in bars:
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.1, f"{b.get_height():.2f}%", ha="center", fontweight="bold")
ax.set_ylabel("MAPE (%)  — lower is better")
ax.set_title("Model Accuracy Comparison", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("chart_model_comparison.png", dpi=150)
plt.close(fig)

print("all charts saved")
