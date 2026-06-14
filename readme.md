# Quantitative Volatility Forecasting Engine (ARMA-EGARCH)

## Overview
This repository contains a production-grade algorithmic pipeline designed to model, diagnose, and forecast financial market volatility. Built entirely in Python, the engine utilizes an ARMA mean equation coupled with an EGARCH variance equation to capture complex market dynamics, including volatility clustering and asymmetric leverage effects (the tendency for negative price shocks to increase volatility more than positive shocks).

The core feature of this project is a mathematically rigorous **Walk-Forward Optimization (WFO)** backtester that guarantees zero look-ahead bias by dynamically re-optimizing the model architecture and MLE parameters on a rolling basis.

## Key Features
* **Dynamic Grid Search:** Automatically selects the optimal ARMA-EGARCH lag orders $(p, q)$ by minimizing the Bayesian Information Criterion (BIC).
* **Maximum Likelihood Estimation (MLE):** Fits model weights using a Student's t-distribution to account for the "fat tails" inherent in financial returns.
* **Residual Diagnostics:** Implements the Ljung-Box test on standardized and squared standardized residuals $(z_t, z_t^2)$ to mathematically prove the model successfully captures all autocorrelation and volatility clustering.
* **Walk-Forward Optimization:** Features a custom backtesting loop that evaluates out-of-sample performance by simulating a real-world trading environment (e.g., quarterly architecture re-optimization and weekly parameter re-fitting).
* **Interactive Visualization:** Leverages `plotly` to automatically generate and export interactive HTML charts comparing realized absolute returns against the EGARCH conditional volatility.

## Project Structure
```text
├── core/
│   ├── __init__.py
│   ├── ingestor.py          # Data ingestion and log-return calculations
│   ├── volatility_diagnostics.py # Autocorrelation (ACF) checks
│   ├── egarch_modeling.py      # Grid search, MLE fitting, and residual testing
│   ├── forecastingengine.py    # Multi-step variance forecasting simulation
│   └── backtester.py           # Walk-Forward Optimization (WFO) loop
├── dataanalysis/               # Auto-generated outputs (TXT summaries, HTML plots)
├── main.py                     # Master execution script
└── requirements.txt