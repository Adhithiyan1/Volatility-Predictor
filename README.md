# Volatility Predictor

A machine learning project that predicts short-term (5-day) stock volatility 
using historical price, volume, and technical indicator data, benchmarked 
against a naive baseline.

## Problem Statement
Financial volatility — how much an asset's price fluctuates — tends to 
cluster: calm periods follow calm periods, turbulent periods follow 
turbulent ones. This project tests whether machine learning models can 
exploit that pattern to forecast volatility 5 trading days ahead, and 
compares them against a simple persistence baseline.

## Dataset
- Source: [Kaggle - NIFTY-50 Stock Market Data](link)
- Stock used: RELIANCE (2000-01-03 to 2021-04-23)
- Place the raw CSV at `data/raw/RELIANCE.csv` before running.

## Methodology
1. **Target**: 5-day forward realized volatility (std dev of log returns, 
   days t+1 to t+5), computed with no lookahead leakage.
2. **Features**: rolling volatility (5/10/21-day), lagged returns, 
   volume change, RSI(14) — all computed using only data up to day t.
3. **Split**: time-based (train: 2000–2018, test: 2019–2021) — no random 
   shuffling, to simulate real-world forecasting.
4. **Models**: naive baseline, Linear Regression, Random Forest Regressor.
5. **Evaluation**: MAE, RMSE, R², compared against the baseline directly.

## Results

| Model             | MAE     | RMSE    | R²      |
|-------------------|---------|---------|---------|
| Baseline (naive)  | 0.00949 | 0.01340 | 0.0499  |
| Linear Regression | 0.01100 | 0.01439 | -0.0961 |
| Random Forest     | 0.00802 | 0.01148 | 0.3028  |

Random Forest outperformed both the baseline and Linear Regression. 
Linear Regression underperformed the baseline, likely due to 
multicollinearity among the volatility features. Feature importance 
showed `volatility_21d`, `volatility_10d`, and `volatility_5d` together 
accounted for ~70% of the Random Forest's decisions — confirming 
volatility clustering as the dominant signal.

![Predicted vs Actual Volatility](reports/line_plot_actual_vs_predicted.png)
![Feature Importance](reports/feature_importance.png)

## Limitations
- All models, including Random Forest, systematically under-predict 
  extreme volatility spikes (e.g., COVID crash, March 2020) — a known 
  limitation, since such shocks have no precedent in training data.
- Trained and evaluated on a single stock (RELIANCE); not yet validated 
  across multiple companies or sectors.
- Random Forest hyperparameters were checked across a small manual set 
  of configurations, not an exhaustive search.

## Project Structure
```
volatility-predictor/
├── data/
│   ├── raw/              # original CSVs (not committed — download from Kaggle)
│   └── processed/        # feature-engineered data, saved after first run
├── notebooks/
│   └── 01_explore_data.ipynb   # exploration + final pipeline
├── src/
│   ├── data_loader.py    # load raw CSV, load/build processed features
│   ├── features.py       # log returns, rolling volatility, RSI, target creation
│   ├── models.py         # baseline, Linear Regression, Random Forest
│   └── evaluate.py       # MAE/RMSE/R2, model comparison table
├── reports/              # saved plots and findings
├── requirements.txt
└── README.md
```

## How to Run
1. Clone the repo and open it in VS Code.
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Download `RELIANCE.csv` from the Kaggle NIFTY-50 dataset (link above) and place it at `data/raw/RELIANCE.csv`.
5. Open `notebooks/01_explore_data.ipynb`, select the `venv` kernel (top right), and run all cells.
6. Processed features are saved automatically to `data/processed/` on first run; subsequent runs load the cached file.

## Future Work
- Extend to multiple NIFTY-50 companies (one model per stock, or a combined model)
- Add an optional Streamlit dashboard for interactive predictions by company
- Try XGBoost and compare against Random Forest
- Use `TimeSeriesSplit` cross-validation for a more rigorous hyperparameter search
- Explore why extreme volatility spikes (e.g. COVID-19 crash) are systematically under-predicted, and whether additional features (e.g. market-wide index volatility) help