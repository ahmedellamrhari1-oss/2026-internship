# 2026 Internship — Task 1: Day-Ahead Electricity Spread Strategy

A systematic day-ahead trading strategy that predicts the hourly electricity spread (spot − futures) using Ridge regression, then takes positions when the predicted spread exceeds a calibrated threshold.

---

## Project Structure

```
2026-internship/
├── data/
│   ├── electricity_prices.csv   # Hourly futures & spot prices (1 year)
│   └── temperature.csv          # Daily temperature in °C (10 years)
├── src/
│   ├── __init__.py
│   ├── config.py                # Paths, hyperparameters, window sizes
│   ├── data.py                  # Data loading & merging
│   ├── features.py              # Feature engineering pipeline
│   ├── model.py                 # Ridge regression pipeline
│   ├── backtest.py              # PnL computation & metrics
│   ├── plots.py                 # Equity curve, drawdown, PnL by hour
│   └── run_backtest.py          # Main entry point
├── outputs/
│   ├── metrics.json             # Out-of-sample metrics
│   └── predictions.csv          # Hourly predictions & PnL
├── Report/
│   ├── Report.md                # Full strategy report
│   └── figures/
│       ├── equity_curve.png
│       ├── drawdown.png
│       └── pnl_by_hour.png
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install numpy pandas scikit-learn matplotlib
```

### 2. Run the backtest

```bash
python -m src.run_backtest
```

This will:
- Load and merge price + temperature data
- Engineer all features (lags, rolling means, calendar, temperature anomaly)
- Train a Ridge regression model on the first 80% of data
- Run an out-of-sample backtest on the last 20%
- Save metrics to `outputs/metrics.json`
- Save predictions to `outputs/predictions.csv`
- Save figures to `Report/figures/`

---

## Results (Out-of-Sample)

| Metric | Value |
|---|---:|
| Total PnL ($/MWh) | 4,496.40 |
| Sharpe (daily, 252) | 5.68 |
| Max Drawdown ($/MWh) | 910.52 |
| Hit Rate (daily) | 65.15% |
| Turnover (hourly) | 14.19% |
| Time in Market | 41.88% |

> ⚠️ The dataset is synthetically generated. Metrics are elevated compared to what would be expected on live market data. See `Report/Report.md` for a full transparency discussion.

---

## Key Design Decisions

- **No data leakage:** all lag/rolling features use a 24h shift, ensuring only day D-1 information is used at decision time
- **Threshold calibrated on train only:** the 60th percentile of `|predicted spread|` is computed on training predictions exclusively
- **Time-based split:** no shuffling — 80% train, 20% test in chronological order
- **Transaction costs:** $0.50/MWh per position change applied to stress-test turnover sensitivity

---

## Dependencies

| Package | Version |
|---|---|
| Python | 3.11 |
| numpy | ≥ 2.0 |
| pandas | ≥ 2.0 |
| scikit-learn | ≥ 1.3 |
| matplotlib | ≥ 3.7 |
