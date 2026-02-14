import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class BacktestMetrics:
    rmse_spread: float
    total_pnl_per_mwh: float
    sharpe_daily_252: float
    sharpe_daily_365: float
    max_drawdown_per_mwh: float
    hit_rate_daily: float
    turnover_hourly: float
    time_in_market: float
    total_transaction_costs: float


def compute_backtest(
    df_test: pd.DataFrame,
    pred_spread: pd.Series,
    threshold: float,
    transaction_cost: float = 0.50,
) -> tuple[pd.DataFrame, BacktestMetrics]:
    """
    Run a simple long/short backtest on the spread.

    Signal logic:
      - If predicted spread > +threshold  → go LONG spread
        (buy spot, sell futures) → PnL = actual_spread
      - If predicted spread < -threshold  → go SHORT spread
        (sell spot, buy futures) → PnL = -actual_spread
      - Otherwise → flat (no trade)

    Transaction costs (default 0.50 $/MWh) are applied on every
    position change (entry, exit, or flip).

    Parameters
    ----------
    df_test          : DataFrame with [datetime, futures_price, spot_price, spread]
    pred_spread      : Series of predicted spreads aligned to df_test rows
    threshold        : minimum |predicted spread| required to trade
    transaction_cost : cost in $/MWh per position change

    Returns
    -------
    pnl_df  : hourly DataFrame with pnl breakdown
    metrics : BacktestMetrics dataclass
    """
    df = df_test.copy().reset_index(drop=True)
    pred = pred_spread.values
    actual = df["spread"].values

    # Position: +1 long, -1 short, 0 flat
    position = np.where(pred > threshold, 1, np.where(pred < -threshold, -1, 0))

    # Gross hourly PnL before costs
    gross_pnl = position * actual

    # Transaction costs charged whenever position changes
    pos_change = np.diff(position, prepend=position[0])
    costs = np.abs(pos_change) * transaction_cost

    # Net PnL after transaction costs
    pnl = gross_pnl - costs

    df["pred_spread"] = pred
    df["position"] = position
    df["gross_pnl"] = gross_pnl
    df["transaction_cost"] = costs
    df["pnl"] = pnl

    # ── Metrics ──────────────────────────────────────────────────────────────

    # RMSE of spread prediction
    rmse = float(np.sqrt(np.mean((pred - actual) ** 2)))

    # Total net PnL
    total_pnl = float(pnl.sum())
    total_costs = float(costs.sum())

    # Daily PnL for Sharpe / hit-rate
    df["date"] = pd.to_datetime(df["datetime"]).dt.normalize()
    daily_pnl = df.groupby("date")["pnl"].sum()

    def sharpe(daily: pd.Series, periods: int) -> float:
        std = daily.std()
        if std == 0 or math.isnan(std):
            return 0.0
        return float(daily.mean() / std * math.sqrt(periods))

    sharpe_252 = sharpe(daily_pnl, 252)
    sharpe_365 = sharpe(daily_pnl, 365)

    # Max drawdown on cumulative net PnL
    cum = np.cumsum(pnl)
    running_max = np.maximum.accumulate(cum)
    drawdown = running_max - cum
    max_dd = float(drawdown.max())

    # Hit rate: fraction of trading days with positive net PnL
    trading_days = daily_pnl[daily_pnl != 0]
    hit_rate = float((trading_days > 0).mean()) if len(trading_days) > 0 else 0.0

    # Turnover: fraction of hours where position changes
    turnover = float(np.mean(pos_change != 0))

    # Time in market: fraction of hours with non-zero position
    time_in_market = float(np.mean(position != 0))

    metrics = BacktestMetrics(
        rmse_spread=rmse,
        total_pnl_per_mwh=total_pnl,
        sharpe_daily_252=sharpe_252,
        sharpe_daily_365=sharpe_365,
        max_drawdown_per_mwh=max_dd,
        hit_rate_daily=hit_rate,
        turnover_hourly=turnover,
        time_in_market=time_in_market,
        total_transaction_costs=total_costs,
    )

    pnl_df = df[[
        "datetime", "spot_price", "futures_price",
        "spread", "pred_spread", "position",
        "gross_pnl", "transaction_cost", "pnl"
    ]].copy()

    return pnl_df, metrics


def save_metrics(metrics: BacktestMetrics, path: Path) -> None:
    """Save metrics dataclass to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(asdict(metrics), f, indent=2)
