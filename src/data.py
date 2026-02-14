import pandas as pd


def load_prices(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def load_temperature(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def merge_prices_temperature(
    prices: pd.DataFrame,
    temps: pd.DataFrame,
) -> pd.DataFrame:
    prices = prices.copy()
    prices["date"] = prices["datetime"].dt.normalize()

    temps = temps.copy()
    temps["date"] = temps["date"].dt.normalize()

    df = prices.merge(temps, on="date", how="left")
    df = df.drop(columns=["date"])
    df = df.sort_values("datetime").reset_index(drop=True)
    return df