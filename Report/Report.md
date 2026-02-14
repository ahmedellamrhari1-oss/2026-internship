# Task 1 — Trading Strategy Report

## Logistics
-When can you start?
May 2026.

-Do you need a US visa for a summer internship?
Yes.

-Interested in full-time after the internship?
Yes.

-Would you need visa sponsorship for full-time?
Yes.

-Expected compensation?
Open to market rate for similar quantitative/engineering internships; happy to discuss based on location and role scope.

-Anything else we should know?
I can share additional details on work authorization status and timing as needed.

-Feedback on this assessment?
I liked that it’s realistic and open-ended while still well-scoped for 3–4 hours. The rolling deadline and allowance for AI tools are also appreciated
---

## Executive Summary

Built a day-ahead strategy predicting hourly spread (spot − futures) using Ridge regression. The model is trained on lagged spread signals, calendar features, and temperature anomaly derived from a 10-year climatology. Positions are taken only when the predicted spread exceeds a threshold calibrated exclusively on training data.

- Model: Ridge regression with StandardScaler + OneHotEncoder pipeline
- Features: lagged spreads, rolling means, hour/day/month, temperature anomaly
- Evaluation: strict time-based 80/20 train/test split — no shuffling, no leakage
- Transaction costs: $0.50/MWh per position change applied throughout

| Metric | Value |
|---|---:|
| Total PnL ($/MWh) | 6,341.62 |
| Sharpe (daily, 252) | 9.37 |
| Max Drawdown ($/MWh) | 246.83 |
| Hit Rate (daily) | 80.95% |
| Time in Market | 36.83% |

> ⚠️ **Transparency note:** These metrics are elevated because the dataset is synthetically generated. See the [Limitations](#limitations--next-steps) section for a full discussion.

---

## Data

- **electricity_prices.csv** — hourly `futures_price` and `spot_price` (1 year, starting Jan 2024)
- **temperature.csv** — daily `temp_c` in °C (10 years of history, used to build climatology)

**Merging strategy:** temperature data is daily; prices are hourly. Each hourly row is joined to the daily temperature for its calendar date, so all hours within a day share the same `temp_c`. In production this would be replaced by hourly day-ahead weather forecasts.

---

## Methodology

### Target

```
spread = spot_price − futures_price
```

### Features

**Calendar**
- `hour` — hour of day (0–23), one-hot encoded
- `dow` — day of week (0=Mon … 6=Sun), one-hot encoded
- `month` — month of year (1–12), one-hot encoded
- `is_weekend` — binary flag

**Price / Spread (all lagged to prevent look-ahead)**
- `spread_lag24`, `spread_lag48` — spread 24h and 48h ago
- `spread_roll24`, `spread_roll168` — 24h and 168h rolling mean of spread (shifted by 1)
- `spot_lag24` — spot price 24h ago
- `spot_roll24` — 24h rolling mean of spot (shifted by 1)

**Temperature**
- `temp_c` — observed daily temperature
- `temp_anomaly` — deviation from 10-year day-of-year climatological mean
- `temp_roll3d`, `temp_roll7d` — 3-day and 7-day trailing means

### Model

Ridge regression (L2, α = 1.0) inside a scikit-learn pipeline:

```
ColumnTransformer
  ├── numeric features  → StandardScaler
  └── categorical features (hour, dow, month) → OneHotEncoder
Ridge(alpha=1.0)
```

Ridge was chosen for stability and robustness to multicollinearity among the lagged features.

### Trading Rule

```
position = +1  if  ŝₕ > τ      (long spread: buy spot, sell futures)
           −1  if  ŝₕ < −τ     (short spread: sell spot, buy futures)
            0  otherwise         (flat)
```

Threshold τ is the **60th percentile of |ŝₕ|** computed on training predictions only — no test-set information is used.

---

## Backtest Design

- **Train:** first 80% of the time series (chronological)
- **Test:** last 20% — never seen during training or threshold calibration
- **No shuffling:** temporal structure preserved throughout
- **Threshold:** τ = 5.2756 $/MWh (60th percentile of |train predictions|)
- **PnL per hour:** `position × spread − transaction_cost × |Δposition|`
- **Transaction cost:** $0.50/MWh on every position change (entry, exit, or reversal)

---

## Results

### Metrics (Out-of-Sample)

| Metric | Value | Notes |
|---|---:|---|
| Total PnL ($/MWh) | 6,341.62 | Net after transaction costs |
| Gross PnL ($/MWh) | 6,432.12 | Before transaction costs |
| Transaction costs paid | 90.50 | $0.50/MWh × position changes |
| RMSE spread | 12.89 $/MWh | Prediction error on test set |
| Sharpe (daily, 252) | 9.37 | ⚠️ Inflated — see note below |
| Sharpe (daily, 365) | 11.27 | ⚠️ Inflated — see note below |
| Max Drawdown ($/MWh) | 246.83 | Peak-to-trough cumulative PnL |
| Hit Rate (daily) | 80.95% | ⚠️ Inflated — see note below |
| Turnover (hourly) | 10.44% | Fraction of hours with position change |
| Time in Market | 36.83% | Fraction of hours with active position |
| Threshold τ | 5.2756 $/MWh | 60th percentile of \|train predictions\| |

### Figures

![Equity Curve](figures/equity_curve.png)
![Drawdown](figures/drawdown.png)
![PnL by Hour](figures/pnl_by_hour.png)

---

## Limitations & Next Steps

### ⚠️ Transparency: Synthetic Data

The dataset is synthetically generated, not sourced from a live electricity market. This has a direct and significant impact on all performance metrics:

- **Sharpe ratio (9.37):** In live trading, a Sharpe above 2–3 is considered exceptional. The value of 9.37 reflects the artificially clean signal-to-noise ratio of synthetic data. Real electricity spreads are noisier, more regime-dependent, and harder to predict.
- **Hit rate (80.95%):** Real systematic strategies typically achieve daily hit rates of 52–58%. The 81% figure is a direct consequence of synthetic predictability.
- **Transaction cost impact:** Costs reduced PnL by only ~$90 ($6,432 → $6,342), roughly 1.4%. In live markets, transaction costs typically reduce PnL by 20–40% due to slippage, bid-ask spreads, and execution latency.
- **Max drawdown ($246.83):** While non-zero, this drawdown is small relative to total PnL. Real strategies face larger and more sustained drawdowns.

The **methodology** is sound and free of data leakage:
- All rolling/lag features use `shift(1)` — no future data in features
- Threshold is calibrated on training data only
- Train/test split is strictly time-based

These design choices would generalize correctly to real data, where metrics would be substantially lower.

### Known Limitations

- Temperature used is **realized**, not forecast — in production, use day-ahead weather model output
- Only **one year of price data** — insufficient to test across different market regimes
- **Linear model only** — Ridge cannot capture non-linear interactions (e.g. temperature × hour interactions during heat waves)
- **Flat position sizing** — always trades 1 MWh regardless of signal strength or volatility
- Transaction costs simplified to a flat per-trade fee (no market impact or settlement timing)

### Suggested Next Steps

- Walk-forward (rolling) cross-validation for more robust out-of-sample estimates
- Gradient boosting (XGBoost / LightGBM) to capture non-linear feature interactions
- Volatility-scaled position sizing to manage risk dynamically
- Day-ahead weather forecast integration to replace realized temperature
- Expand to 3–5 years of data for better seasonal regime coverage

---

## AI Disclosure

AI tools were used for assistance with code debugging, report structure, and sanity-checking outputs. All modeling decisions — feature selection, model choice, backtest design, leakage prevention, and interpretation of results — were made independently. The transparency notes regarding synthetic data limitations reflect my own judgment.
