from pathlib import Path
import numpy as np
import pandas as pd

from .config import (
    PRICES_CSV, TEMPS_CSV,
    TRAIN_FRAC, THRESH_Q,
    FIG_DIR, OUTPUT_DIR
)
from .data import load_prices, load_temperature, merge_prices_temperature
from .features import (
    build_climatology,
    add_temperature_features,
    add_calendar_features,
    add_spread_and_price_features,
    add_temp_rolling_features,
    make_model_frame
)
from .model import build_model
from .backtest import compute_backtest, save_metrics
from .plots import save_equity_curve, save_drawdown, save_pnl_by_hour


def ensure_dirs():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    ensure_dirs()

    # Load + merge
    prices = load_prices(str(PRICES_CSV))
    temps = load_temperature(str(TEMPS_CSV))
    df = merge_prices_temperature(prices, temps)

    # Feature engineering
    clim = build_climatology(temps)
    df = add_temperature_features(df, clim)
    df = add_calendar_features(df)
    df = add_spread_and_price_features(df)      # includes spread + lag/roll features
    df = add_temp_rolling_features(df)

    df_clean, num_features, cat_features = make_model_frame(df)

    # Train/test split (time-based)
    split = int(len(df_clean) * TRAIN_FRAC)
    train = df_clean.iloc[:split].copy()
    test = df_clean.iloc[split:].copy()

    X_train = train[num_features + cat_features]
    y_train = train["spread"]
    X_test = test[num_features + cat_features]
    y_test = test["spread"]

    # Model fit
    model = build_model(num_features, cat_features, alpha=1.0)
    model.fit(X_train, y_train)

    train_pred = pd.Series(model.predict(X_train), index=train.index, name="pred_spread")
    test_pred = pd.Series(model.predict(X_test), index=test.index, name="pred_spread")

    # Threshold chosen from TRAIN only (no peeking at test)
    thr = float(np.quantile(np.abs(train_pred.values), THRESH_Q))

    # Backtest
    pnl_df, metrics = compute_backtest(
        df_test=test[["datetime", "futures_price", "spot_price", "spread"]].copy(),
        pred_spread=pd.Series(test_pred.values, index=test["datetime"].values),
        threshold=thr,
    )

    # Save artifacts
    metrics_path = OUTPUT_DIR / "metrics.json"
    preds_path = OUTPUT_DIR / "predictions.csv"

    save_metrics(metrics, metrics_path)
    pnl_df.to_csv(preds_path, index=False)

    save_equity_curve(pnl_df, FIG_DIR / "equity_curve.png")
    save_drawdown(pnl_df, FIG_DIR / "drawdown.png")
    save_pnl_by_hour(pnl_df, FIG_DIR / "pnl_by_hour.png")

    # Print summary
    print("=== Out-of-sample results ===")
    print(f"Threshold (from train |pred| quantile {THRESH_Q:.2f}): {thr:.4f}")
    print(f"RMSE spread:          {metrics.rmse_spread:.4f}")
    print(f"Total PnL ($/MWh):    {metrics.total_pnl_per_mwh:.2f}")
    print(f"Sharpe daily (252):   {metrics.sharpe_daily_252:.2f}")
    print(f"Sharpe daily (365):   {metrics.sharpe_daily_365:.2f}")
    print(f"Max drawdown ($/MWh): {metrics.max_drawdown_per_mwh:.2f}")
    print(f"Hit rate (daily):     {metrics.hit_rate_daily:.2%}")
    print(f"Turnover (hourly):    {metrics.turnover_hourly:.2%}")
    print(f"Time in market:       {metrics.time_in_market:.2%}")
    print()
    print(f"Saved: {metrics_path}")
    print(f"Saved: {preds_path}")
    print(f"Saved figures to: {FIG_DIR}")


if __name__ == "__main__":
    main()
