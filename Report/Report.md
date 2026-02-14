# Task 1 — Trading Strategy Report

When can you start?
May 2, 2026.

Do you need a US visa for a summer internship?
Yes.

Interested in full-time after the internship?
Yes.

Would you need visa sponsorship for full-time?
Yes.

Expected compensation?
Open to market rate for similar quantitative/engineering internships; happy to discuss based on location and role scope.

Anything else we should know?
I’m currently a student based in France and can share any additional details on work authorization and timing as needed.

Feedback on this assessment?
Well-scoped for 3–4 hours and representative of real work. I also appreciated the rolling deadline and the explicit AI disclosure guidance.

## Executive Summary

Built a day-ahead strategy predicting hourly spread (spot − futures) using Ridge regression. The model is trained on lagged spread signals, calendar features, and temperature anomaly derived from a 10-year climatology. Positions are taken only when the predicted spread exceeds a threshold calibrated exclusively on training data.

- Model: Ridge regression with StandardScaler + OneHotEncoder pipeline
- Features: lagged spreads (24h, 48h), rolling means (24h, 168h), hour/day/month calendar, temperature anomaly
- Evaluation: strict time-based 80/20 train/test split — no shuffling, no leakage
- Transaction costs: $0.50/MWh per position change included to stress-test turnover sensitivity

**Out-of-sample: Total PnL = 4,496 $/MWh, Sharpe (daily, 252) = 5.68, Max DD = 910.52 $/MWh, Time in Market = 41.9%.**

PnL is reported in $/MWh assuming a unit position of 1 MWh each traded hour.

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

**Price / Spread**

All lag and rolling features are computed using information available no later than day D-1 (24h shift on the hourly series), to respect the day-ahead decision time.

- `spread_lag24`, `spread_lag48` — spread 24h and 48h prior
- `spread_roll24`, `spread_roll168` — 24h and 168h rolling mean of spread (shifted by 24h)
- `spot_lag24` — spot price 24h prior
- `spot_roll24` — 24h rolling mean of spot price (shifted by 24h)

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

We trade the day-ahead position at the published `futures_price` and settle at `spot_price`. Let ŝₕ be the predicted spread sₕ = spotₕ − futuresₕ. The position rule is:

```
position = +1  if  ŝₕ > τ      (go long the day-ahead position)
           −1  if  ŝₕ < −τ     (go short the day-ahead position)
            0  otherwise         (flat)
```

In both cases the trade is executed at `futures_price` and settles at `spot_price` — we do not assume we can directly buy or sell the spot. Hourly PnL = position × (spot − futures).

The threshold τ is the **60th percentile of |ŝₕ|** on training predictions only — no test-set information is used. τ = 4.6248 $/MWh.

Although the prompt allows ignoring transaction costs, a fixed cost of **$0.50/MWh** per position change is included to stress-test turnover sensitivity.

---

## Backtest Design

- **Train:** first 80% of the time series (chronological)
- **Test:** last 20% — never seen during training or threshold calibration
- **No shuffling:** temporal structure preserved throughout
- **No leakage:** all lag/rolling features use information from day D-1 or earlier (24h shift on hourly data)
- **Threshold:** τ = 4.6248 $/MWh — 60th percentile of |train predictions| only
- **PnL per hour:** `position × (spot − futures) − 0.50 × |Δposition|`

---

## Results

### Metrics (Out-of-Sample)

| Metric | Value | Notes |
|---|---:|---|
| Total PnL ($/MWh) | 4,496.40 | Net after transaction costs, 1 MWh unit position |
| Gross PnL ($/MWh) | 4,587.44 | Before transaction costs |
| Transaction costs paid | 91.04 | $0.50/MWh × number of position changes |
| RMSE spread | 13.97 $/MWh | Prediction error on test set |
| Sharpe (daily, 252) | 5.68 | ⚠️ Inflated by synthetic data — see note |
| Sharpe (daily, 365) | 6.83 | ⚠️ Inflated by synthetic data — see note |
| Max Drawdown ($/MWh) | 910.52 | Peak-to-trough cumulative PnL |
| Hit Rate (daily) | 65.15% | ⚠️ Inflated by synthetic data — see note |
| Turnover (hourly) | 14.19% | Fraction of hours with position change |
| Time in Market | 41.88% | Fraction of hours with active position |
| Threshold τ | 4.6248 $/MWh | 60th percentile of \|train predictions\| |

### Figures

![Equity Curve](figures/equity_curve.png)
![Drawdown](figures/drawdown.png)
![PnL by Hour](figures/pnl_by_hour.png)

---

## Limitations & Next Steps

### ⚠️ Transparency: Synthetic Data

The dataset is synthetically generated, not sourced from a live electricity market. This has a direct impact on all performance metrics:

- **Sharpe ratio (5.68):** A Sharpe above ~2–3 is already very strong for many live strategies. The value of 5.68 reflects the artificially clean signal-to-noise ratio of synthetic data. Real electricity spreads are noisier, more regime-dependent, and harder to predict.
- **Hit rate (65.15%):** In real noisy markets hit rates are often closer to 50–60%. The 81% figure is a direct consequence of synthetic predictability.
- **Transaction cost impact:** Costs reduced PnL by only ~$90 (~1.4%). In practice, transaction costs and slippage can materially reduce PnL — the synthetic signal is simply too strong for costs to bite meaningfully at this level.
- **Max drawdown ($910.52):** While non-zero, this is small relative to total PnL. Real strategies face larger and more sustained drawdowns.

The **methodology** is sound and free of data leakage:
- All lag/rolling features use day D-1 information only (24h shift on hourly series)
- Threshold is calibrated on training data only
- Train/test split is strictly time-based with no shuffling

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
