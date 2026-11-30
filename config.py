"""
config.py - all settings in one place. Edit values here, not in the other files.
"""
from pathlib import Path

# --- Folders (created automatically, relative to where you run the scripts) ---
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"                  # CSV files exactly as downloaded
MATCHES_FILE = DATA_DIR / "matches.csv"     # all played matches, merged into one file
FEATURES_FILE = DATA_DIR / "features.csv"   # one row per match with the model inputs
PREDICTIONS_FILE = DATA_DIR / "backtest_predictions.csv"  # model probabilities for this season's matches
BETS_FILE = DATA_DIR / "backtest_bets.csv"                # the simulated value bets

# --- Data source: football-data.co.uk (free CSVs: results, shots, fouls, cards, odds) ---
BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

LEAGUES = {
    "E0": "England - Premier League",
    "SP1": "Spain - La Liga",
    "D1": "Germany - Bundesliga",
    "I1": "Italy - Serie A",
    "F1": "France - Ligue 1",
}

# Season code = start year + end year, two digits each: 2526 means 2025/26.
# Older seasons are used for training only (and to "warm up" Elo ratings: with just one
# season of history Elo started from zero and badly underrated teams like Bayern or Real Madrid).
# The current season is used for backtesting and betting.
SEASONS = ["2223", "2324", "2425", "2526", "2627"]
CURRENT_SEASON = "2627"

# --- Betting rules ---
MIN_EDGE = 0.03   # flag a bet only if model probability beats the bookmaker's implied probability by 3%
