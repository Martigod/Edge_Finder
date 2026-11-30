"""
download_data.py - downloads match CSVs from football-data.co.uk and merges them.

Run:  python download_data.py
Re-run any time to refresh the current season with the newest results.

Output: data/raw/<season>_<league>.csv  (untouched downloads)
        data/matches.csv                (all played matches, one file)
"""
import sys
import time

import pandas as pd
import requests

from config import BASE_URL, LEAGUES, MATCHES_FILE, RAW_DIR, SEASONS


def download_one(season, league):
    """Download one league-season CSV and save it unchanged. Returns the file path."""
    url = BASE_URL.format(season=season, league=league)
    response = requests.get(
        url,
        headers={"User-Agent": "Mozilla/5.0 (personal football research script)"},
        timeout=30,
    )
    response.raise_for_status()  # stops with an error on 404 etc.
    path = RAW_DIR / f"{season}_{league}.csv"
    path.write_bytes(response.content)
    return path


def read_one(path, season, league):
    """Read a raw CSV and keep only played matches, with clean dates."""
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")  # utf-8-sig also strips a hidden BOM
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]       # drop empty junk columns
    # played matches only; .copy() merges the many small column blocks created by the
    # filtering above (avoids pandas "DataFrame is highly fragmented" warnings later)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"]).copy()
    # Dates come as dd/mm/yy or dd/mm/yyyy depending on the file
    return df.assign(
        Date=pd.to_datetime(df["Date"], dayfirst=True, format="mixed"),
        Season=season,
        League=league,
    )


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []

    for season in SEASONS:
        for league in LEAGUES:
            try:
                path = download_one(season, league)
                df = read_one(path, season, league)
                print(f"OK    {season} {league}: {len(df):4d} played matches, "
                      f"last on {df['Date'].max().date()}")
                frames.append(df)
            except Exception as error:  # one bad file should not stop the others
                print(f"FAIL  {season} {league}: {error}")
            time.sleep(1)  # be polite to the free server

    if not frames:
        sys.exit("Nothing was downloaded. Check your internet connection.")
    if len(frames) < len(SEASONS) * len(LEAGUES):
        print("WARNING: some files failed (see FAIL lines above). Continuing with the rest.")

    matches = pd.concat(frames, ignore_index=True).sort_values("Date", kind="stable")
    matches.to_csv(MATCHES_FILE, index=False)
    print(f"\nSaved {len(matches)} matches to {MATCHES_FILE}")


if __name__ == "__main__":
    main()
