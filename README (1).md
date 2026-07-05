# Predictive Analytics Using Historical Data

A predictive modeling project that forecasts future sales trends from historical data, comparing regression and time-series (SARIMA) approaches, with full data cleaning, evaluation, and 12-month forward forecasting.

## Overview

This project builds and evaluates predictive models on three years of historical daily sales data (2023–2025) to forecast future trends. It covers the complete workflow: cleaning noisy historical data, engineering time-based features, training multiple forecasting models, rigorously validating accuracy, and producing a 12-month forecast with confidence intervals.

## Features

- **Historical Data Generation** — 1,096 days of realistic daily sales data with trend, yearly & weekly seasonality, holiday effects, and injected data-quality issues (missing values, outliers)
- **Data Cleaning** — IQR-based outlier detection and time-based linear interpolation for missing values
- **Feature Engineering** — cyclical (sine/cosine) encodings for month and day-of-year, weekday/weekend flags, continuous time index
- **Two Modeling Approaches**:
  - Regression models (Linear Regression, Random Forest) on daily data
  - SARIMA time-series model on monthly aggregated data
- **Rigorous Evaluation** — chronological train/test splits (no data leakage), MAE / RMSE / MAPE / R² metrics
- **12-Month Forecast** — SARIMA forecast with 80% confidence intervals
- **Visualizations** — data cleaning before/after, trend charts, actual-vs-predicted validation, model comparison, full forecast chart

## Results

| Model | Granularity | MAPE | Notes |
|---|---|---|---|
| Linear Regression | Daily | 7.40% | Captures trend + basic seasonality |
| Random Forest | Daily | 7.52% | Similar accuracy to linear model on this data |
| **SARIMA(1,1,1)(1,1,1,12)** | Monthly | **1.15%** | Best performer — purpose-built for seasonal time series |

The SARIMA model on monthly-aggregated data significantly outperformed daily regression models, since aggregation smooths noise and SARIMA's seasonal component directly models the yearly pattern.

## File Structure

| File / Folder | Description |
|---|---|
| `Predictive_Analytics_Report.docx` | Full write-up: objective, methodology, evaluation, forecast, and insights |
| `generate_historical_data.py` | Generates the synthetic historical daily sales dataset |
| `preprocess.py` | Cleans data (outlier detection, interpolation) and engineers features |
| `regression_model.py` | Trains/evaluates Linear Regression & Random Forest, forecasts 90 days |
| `sarima_model.py` | Trains/evaluates SARIMA, forecasts 12 months with confidence intervals |
| `visualize.py` | Generates all charts |
| `data/` | Raw and cleaned datasets, model predictions, and forecasts (CSV) |
| `charts/` | All generated visualization images |

## How to Reproduce

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib

python generate_historical_data.py   # creates historical_sales_raw.csv
python preprocess.py                 # cleans data, creates historical_sales_clean.csv, monthly_sales.csv
python regression_model.py           # trains regression models, 90-day forecast
python sarima_model.py               # trains SARIMA, 12-month forecast
python visualize.py                  # generates all charts
```

To forecast your own data, replace the date/value columns in the generated CSV with your own series and rerun the pipeline from `preprocess.py` onward.

## Tech Stack

- **pandas / NumPy** — data manipulation and feature engineering
- **scikit-learn** — LinearRegression, RandomForestRegressor, evaluation metrics
- **statsmodels** — SARIMAX for seasonal time-series forecasting
- **Matplotlib** — visualization

## Learning Outcomes

This project demonstrates:
- Cleaning and preprocessing real-world-style historical data (missing values, outliers)
- Building both regression-based and dedicated time-series forecasting models
- Proper temporal validation (avoiding data leakage in time series)
- Evaluating forecast accuracy with standard metrics (MAE, RMSE, MAPE)
- Communicating a forward-looking forecast with uncertainty bounds for business planning
