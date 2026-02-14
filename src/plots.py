from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving files
import matplotlib.pyplot as plt


def save_equity_curve(pnl_df: pd.DataFrame, path: Path) -> None:
    """
    Plot cumulative PnL (equity curve) over time and save to file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cum_pnl = pnl_df["pnl"].cumsum()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(pd.to_datetime(pnl_df["datetime"]), cum_pnl, linewidth=1.0, color="steelblue")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title("Equity Curve — Cumulative PnL ($/MWh)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative PnL ($/MWh)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_drawdown(pnl_df: pd.DataFrame, path: Path) -> None:
    """
    Plot the drawdown from peak cumulative PnL and save to file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    cum_pnl = pnl_df["pnl"].cumsum().values
    running_max = np.maximum.accumulate(cum_pnl)
    drawdown = running_max - cum_pnl

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.fill_between(
        pd.to_datetime(pnl_df["datetime"]),
        -drawdown,
        0,
        color="tomato",
        alpha=0.7,
    )
    ax.set_title("Drawdown ($/MWh)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown ($/MWh)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_pnl_by_hour(pnl_df: pd.DataFrame, path: Path) -> None:
    """
    Bar chart of average PnL grouped by hour-of-day and save to file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    df = pnl_df.copy()
    df["hour"] = pd.to_datetime(df["datetime"]).dt.hour
    hourly = df.groupby("hour")["pnl"].mean()

    colors = ["tomato" if v < 0 else "steelblue" for v in hourly.values]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(hourly.index, hourly.values, color=colors, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Average PnL by Hour of Day ($/MWh)")
    ax.set_xlabel("Hour")
    ax.set_ylabel("Avg PnL ($/MWh)")
    ax.set_xticks(range(24))
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
