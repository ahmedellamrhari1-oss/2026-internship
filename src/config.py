from pathlib import Path

# Project root = folder that contains /src, /data, /Report, /outputs
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
REPORT_DIR = ROOT / "Report"          # <-- matches your folder name
FIG_DIR = REPORT_DIR / "figures"
OUTPUT_DIR = ROOT / "outputs"

PRICES_CSV = DATA_DIR / "electricity_prices.csv"
TEMPS_CSV = DATA_DIR / "temperature.csv"

TRAIN_FRAC = 0.80
THRESH_Q = 0.60  # quantile of |train_pred| used as trading threshold

# Spread feature windows (hours)
LAG_1 = 24
LAG_2 = 48
ROLL_1 = 24
ROLL_2 = 168

# Temperature rolling windows (days)
TEMP_ROLL_3D = 3
TEMP_ROLL_7D = 7

RANDOM_STATE = 0
