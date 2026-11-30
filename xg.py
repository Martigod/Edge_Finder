"""
xg.py - expected goals (xG) for every match, from two free sources:

  1. Understat (understat.com): xG for all 5 leagues since 2014. Downloaded once per league-season
     and kept in data/raw/understat_<league>_<season>.json, so old seasons are never fetched again.
     If the site is down (in late 2026 it showed "We will come back soon"), it is simply skipped.
  2. football-data.co.uk columns HxG / AxG: only from season 2026/27 on, but come with download_data.py.

xG = how many goals a team "should" have scored from the chances it had. It shows how well a team
really plays better than goals do (goals have a lot of luck in them).

Run:  python xg.py          (downloads what is missing from Understat, then reports coverage)
features.py calls add_xg() itself and uses only the files already downloaded (no internet needed).
"""
import json
import re
import time

import numpy as np
import pandas as pd
import requests

from config import LEAGUES, MATCHES_FILE, RAW_DIR, SEASONS
from odds_api import make_name_matcher   # same name matching as for The Odds API

UNDERSTAT_LEAGUES = {"E0": "EPL", "SP1": "La_liga", "D1": "Bundesliga", "I1": "Serie_A", "F1": "Ligue_1"}
HEADERS = {"User-Agent": "Mozilla/5.0 (personal football research script)"}

# Understat team names that the automatic matching cannot guess. Left = Understat, right = football-data.
UNDERSTAT_NAMES = {
    "Manchester United": "Man United", "Manchester City": "Man City",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Newcastle United": "Newcastle", "Paris Saint Germain": "Paris SG",
    "Atletico Madrid": "Ath Madrid", "Athletic Club": "Ath Bilbao", "Real Sociedad": "Sociedad",
    "Rayo Vallecano": "Vallecano", "Espanyol": "Espanol", "Celta Vigo": "Celta", "Real Betis": "Betis",
    "Borussia M.Gladbach": "M'gladbach", "Eintracht Frankfurt": "Ein Frankfurt", "FC Cologne": "FC Koln",
    "Bayer Leverkusen": "Leverkusen", "Borussia Dortmund": "Dortmund", "RasenBallsport Leipzig": "RB Leipzig",
    "AC Milan": "Milan", "Parma Calcio 1913": "Parma", "Deportivo La Coruna": "La Coruna",
}


def understat_season(season):
    """Our code '2425' -> Understat's '2024' (the year the season starts)."""
    return "20" + season[:2]


def cache_file(league, season):
    return RAW_DIR / f"understat_{league}_{season}.json"


def fetch_understat(league, season):
    """Match list of one league-season from Understat, or None if the site does not give it."""
    code, year = UNDERSTAT_LEAGUES[league], understat_season(season)
    page = f"https://understat.com/league/{code}/{year}"
    # newer site: a JSON endpoint
    r = requests.get(f"https://understat.com/getLeagueData/{code}/{year}", timeout=30,
                     headers={**HEADERS, "X-Requested-With": "XMLHttpRequest", "Referer": page})
    if r.ok and r.headers.get("content-type", "").startswith("application/json"):
        data = r.json()
        return data.get("dates") or data.get("datesData")
    # older site: the data sits inside the page as  var datesData = JSON.parse('...')
    r = requests.get(page, timeout=30, headers=HEADERS)
    m = re.search(r"datesData\s*=\s*JSON\.parse\('(.+?)'\)", r.text)
    if m:
        return json.loads(m.group(1).encode().decode("unicode_escape"))
    return None


def download_understat(seasons=SEASONS):
    """Downloads every league-season not in the cache yet. The current season is always refreshed."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season in seasons:
        for league in LEAGUES:
            path = cache_file(league, season)
            if path.exists() and season != SEASONS[-1]:
                continue   # an old season does not change any more
            try:
                matches = fetch_understat(league, season)
            except requests.RequestException as error:
                print(f"FAIL  Understat {season} {league}: {error}")
                matches = None
            if matches is None:
                print(f"SKIP  Understat {season} {league}: no data (site down or changed)")
                if league == next(iter(LEAGUES)) and season == seasons[0]:
                    print("      Understat seems unavailable - stopping. Try again later.")
                    return
                continue
            path.write_text(json.dumps(matches), encoding="utf-8")
            print(f"OK    Understat {season} {league}: {len(matches)} matches")
            time.sleep(2)   # be polite


def read_understat(matches):
    """All cached Understat matches as a table Date, HomeTeam, AwayTeam, HxG_u, AxG_u
    with football-data team names."""
    rows, unknown = [], set()
    for league in LEAGUES:
        known = set(matches.loc[matches["League"] == league, "HomeTeam"]) | \
                set(matches.loc[matches["League"] == league, "AwayTeam"])
        match_name = make_name_matcher(known)
        for path in sorted(RAW_DIR.glob(f"understat_{league}_*.json")):
            for m in json.loads(path.read_text(encoding="utf-8")):
                if not m.get("isResult"):
                    continue
                names = []
                for side in ("h", "a"):
                    title = m[side]["title"]
                    name = UNDERSTAT_NAMES.get(title) or match_name(title)
                    if name is None:
                        unknown.add(f"{league}: {title}")
                    names.append(name)
                if None in names:
                    continue
                rows.append({"Date": pd.Timestamp(m["datetime"]).normalize(),
                             "HomeTeam": names[0], "AwayTeam": names[1],
                             "HxG_u": float(m["xG"]["h"]), "AxG_u": float(m["xG"]["a"])})
    if unknown:
        print("Understat: unknown team names (add them to UNDERSTAT_NAMES in xg.py):",
              ", ".join(sorted(unknown)))
    return pd.DataFrame(rows, columns=["Date", "HomeTeam", "AwayTeam", "HxG_u", "AxG_u"])


def add_xg(matches):
    """Returns the matches with HxG / AxG filled: football-data first, Understat where that is empty."""
    matches = matches.copy()
    for c in ("HxG", "AxG"):
        if c not in matches.columns:
            matches[c] = np.nan
        matches[c] = pd.to_numeric(matches[c], errors="coerce")
    u = read_understat(matches)
    if u.empty:
        return matches
    # Understat dates can differ by a day (time zones): match on teams + date within 1 day
    merged = matches.reset_index().merge(u, on=["HomeTeam", "AwayTeam"], how="inner")
    merged = merged[(merged["Date_x"] - merged["Date_y"]).abs() <= pd.Timedelta(days=1)]
    merged = merged.drop_duplicates("index").set_index("index")
    for c in ("HxG", "AxG"):
        fill = matches.loc[merged.index, c].isna()
        matches.loc[fill[fill].index, c] = merged.loc[fill[fill].index, f"{c}_u"]
    return matches


def main():
    download_understat()
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    with_xg = add_xg(matches)
    has = with_xg["HxG"].notna() & with_xg["AxG"].notna()
    print("\nxG coverage (matches with xG / all matches):")
    print(with_xg.assign(has=has).groupby(["Season", "League"])["has"].agg(["sum", "size"])
          .unstack("League").to_string())


if __name__ == "__main__":
    main()
