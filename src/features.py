import pandas as pd
import numpy as np

from .config import (
    LAG_1, LAG_2, ROLL_1, ROLL_2,
    TEMP_ROLL_3D, TEMP_ROLL_7D,
)


def build_climatology(temps: pd.DataFrame) -> pd.DataFrame:
    """
    Build a day-of-year climatology from daily temperature data.
    Returns a DataFrame indexed by day-of-year (1–366) with column 'temp_clim'.
    """
    temps = temps.copy()
    temps["doy"] = temps["date"].dt.dayofyear
    clim = temps.groupby("doy")["temp_c"].mean().rename("temp_clim")
    return clim.reset_index()


def add_temperature_features(df: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """
    Add temperature anomaly: temp_c minus the climatological average for that day-of-year.
    """
    df = df.copy()
    df["doy"] = df["datetime"].dt.dayofyear
    df = df.merge(clim, on="doy", how="left")
    df["temp_anomaly"] = df["temp_c"] - df["temp_clim"]
    df = df.drop(columns=["doy"])
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add calendar-based features: hour, day-of-week, month, and is_weekend flag.
    """
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["dow"] = df["datetime"].dt.dayofweek      # 0=Monday, 6=Sunday
    df["month"] = df["datetime"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    return df


def add_spread_and_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute spread = spot - futures, then add lagged and rolling features
    for both spread and spot_price.
    """
    df = df.copy()
    df["spread"] = df["spot_price"] - df["futures_price"]

    # Lagged spread
    df[f"spread_lag{LAG_1}"] = df["spread"].shift(LAG_1)
    df[f"spread_lag{LAG_2}"] = df["spread"].shift(LAG_2)

    # Rolling mean of spread
    df[f"spread_roll{ROLL_1}"] = df["spread"].shift(24).rolling(ROLL_1).mean()
    df[f"spread_roll{ROLL_2}"] = df["spread"].shift(24).rolling(ROLL_2).mean()

    # Lagged spot price
    df[f"spot_lag{LAG_1}"] = df["spot_price"].shift(LAG_1)

    # Rolling mean of spot price
    df[f"spot_roll{ROLL_1}"] = df["spot_price"].shift(24).rolling(ROLL_1).mean()

    return df


def add_temp_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add rolling means of temp_c over 3-day and 7-day windows (in hours).
    """
    df = df.copy()
    hours_3d = TEMP_ROLL_3D * 24
    hours_7d = TEMP_ROLL_7D * 24

    df[f"temp_roll{TEMP_ROLL_3D}d"] = (
        df["temp_c"].shift(24).rolling(hours_3d).mean()
    )
    df[f"temp_roll{TEMP_ROLL_7D}d"] = (
        df["temp_c"].shift(24).rolling(hours_7d).mean()
    )
    return df


def make_model_frame(df: pd.DataFrame):
    """
    Drop rows with NaNs introduced by lags/rolling, and define feature lists.

    Returns:
        df_clean      – cleaned DataFrame
        num_features  – list of numeric feature column names
        cat_features  – list of categorical feature column names
    """
    from .config import LAG_1, LAG_2, ROLL_1, ROLL_2, TEMP_ROLL_3D, TEMP_ROLL_7D

    num_features = [
        # Temperature signals (known ahead of time or lagged)
        "temp_c",
        "temp_anomaly",
        f"temp_roll{TEMP_ROLL_3D}d",
        f"temp_roll{TEMP_ROLL_7D}d",
        # Lagged spread (past values only — no leakage)
        f"spread_lag{LAG_1}",
        f"spread_lag{LAG_2}",
        f"spread_roll{ROLL_1}",
        f"spread_roll{ROLL_2}",
        # Lagged spot price (past values only)
        f"spot_lag{LAG_1}",
        f"spot_roll{ROLL_1}",
        # Weekend flag
        "is_weekend",
    ]

    cat_features = ["hour", "dow", "month"]

    df_clean = df.dropna(subset=num_features + ["spread"]).copy()
    df_clean = df_clean.reset_index(drop=True)

    return df_clean, num_features, cat_features
