"""
injuries.py - do injuries/suspensions give an edge OVER the betting market?

Data: API-Football (free plan: 100 requests/day, seasons 2022/23 - 2024/25 only - NOT the current one).
One request per league-season (15 in total), saved in data/raw/injuries_<league>_<season>.json,
so they are downloaded only once.

The test: for each team in each match, count its players listed as "Missing Fixture" (out) and
"Questionable" (doubtful). Then compare how often teams WON with the market's estimate
(average pre-match odds, margin removed). If teams with many players out win LESS often than the
market says, the market under-reacts to injuries -> an edge. If won ~= market, the odds already
include the injuries and paying for current-season data is not worth it.

Limit: a missing reserve counts the same as a missing star (no player importance in the free data).

Run:  python injuries.py      (needs your key in api_football_key.txt and data/features.csv)
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from config import FEATURES_FILE, LEAGUES, RAW_DIR
from odds_api import make_name_matcher
from situations import team_rows

API_URL = "https://v3.football.api-sports.io/injuries"
KEY_FILE = Path("api_football_key.txt")
API_LEAGUES = {"E0": 39, "SP1": 140, "D1": 78, "I1": 135, "F1": 61}
API_SEASONS = {"2223": 2022, "2324": 2023, "2425": 2024}   # free plan: only these

# API-Football team names the automatic matching cannot guess. Left = API-Football, right = football-data.
TEAM_NAMES = {
    "Manchester United": "Man United", "Manchester City": "Man City", "Nottingham Forest": "Nott'm Forest",
    "Wolves": "Wolves", "Newcastle": "Newcastle", "Paris Saint Germain": "Paris SG",
    "Atletico Madrid": "Ath Madrid", "Athletic Club": "Ath Bilbao", "Real Sociedad": "Sociedad",
    "Rayo Vallecano": "Vallecano", "Espanyol": "Espanol", "Celta Vigo": "Celta", "Real Betis": "Betis",
    "Borussia Monchengladbach": "M'gladbach", "Eintracht Frankfurt": "Ein Frankfurt", "1. FC Köln": "FC Koln",
    "Bayer Leverkusen": "Leverkusen", "Borussia Dortmund": "Dortmund", "1899 Hoffenheim": "Hoffenheim",
    "FSV Mainz 05": "Mainz", "AC Milan": "Milan", "Inter": "Inter", "AS Roma": "Roma",
    "Stade Brestois 29": "Brest", "Clermont Foot": "Clermont",
}


def cache_file(league, season):
    return RAW_DIR / f"injuries_{league}_{season}.json"


def download(key):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for season, api_season in API_SEASONS.items():
        for league, league_id in API_LEAGUES.items():
            path = cache_file(league, season)
            if path.exists():
                continue
            r = requests.get(API_URL, headers={"x-apisports-key": key}, timeout=60,
                             params={"league": league_id, "season": api_season})
            r.raise_for_status()
            data = r.json()
            if data.get("errors"):
                print(f"FAIL  {season} {league}: {data['errors']}")
                continue
            path.write_text(json.dumps(data["response"]), encoding="utf-8")
            left = r.headers.get("x-ratelimit-requests-remaining", "?")
            print(f"OK    {season} {league}: {data['results']} injury records (requests left today: {left})")
            time.sleep(7)   # free plan: max 10 requests per minute


def injury_counts(features):
    """Table Date, Team, n_out, n_doubtful per team and match, with football-data team names."""
    rows, unknown = [], set()
    for league in LEAGUES:
        known = set(features.loc[features["League"] == league, "HomeTeam"]) | \
                set(features.loc[features["League"] == league, "AwayTeam"])
        match_name = make_name_matcher(known)
        for path in sorted(RAW_DIR.glob(f"injuries_{league}_*.json")):
            for x in json.loads(path.read_text(encoding="utf-8")):
                api_name = x["team"]["name"]
                team = TEAM_NAMES.get(api_name) or match_name(api_name)
                if team is None:
                    unknown.add(f"{league}: {api_name}")
                    continue
                rows.append({"Date": pd.Timestamp(x["fixture"]["date"]).tz_convert(None).normalize(),
                             "Team": team, "player": x["player"]["id"],
                             "out": x["player"]["type"] == "Missing Fixture"})
    if unknown:
        print("Unknown team names (skipped) - add to TEAM_NAMES in injuries.py:", ", ".join(sorted(unknown)))
    inj = pd.DataFrame(rows).drop_duplicates(["Date", "Team", "player"])
    return (inj.groupby(["Date", "Team"])
               .agg(n_out=("out", "sum"), n_doubtful=("out", lambda s: (~s).sum()))
               .reset_index())


def line(label, g):
    n = len(g)
    if n < 30:
        return f"  {label:34s} n={n:5d}  (too few)"
    won, mkt = g["won"].mean(), g["mkt"].mean()
    se = np.sqrt(won * (1 - won) / n)
    roi = np.where(g["won"], g["odds_avg"] - 1, -1).mean()
    return (f"  {label:34s} n={n:5d}  won={won:5.1%}  market={mkt:5.1%}  "
            f"diff={100 * (won - mkt):+5.1f}pp (+/-{100 * se:.1f})  ROI at avg odds={roi:+6.1%}")


def main():
    key = KEY_FILE.read_text(encoding="utf-8").strip() if KEY_FILE.exists() else ""
    if key:
        download(key)
    else:
        print(f"No key in {KEY_FILE} - using only files already downloaded")

    features = pd.read_csv(FEATURES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    t = team_rows(features[features["Season"].isin(API_SEASONS)])
    t = t.dropna(subset=["won", "mkt", "odds_avg"])
    t["won"] = t["won"].astype(bool)

    counts = injury_counts(features)
    # injury dates can differ from football-data by a day (time zones): try the same day, then +-1
    t = t.reset_index(drop=True)
    t["n_out"], t["n_doubtful"] = np.nan, np.nan
    for shift in (0, 1, -1):
        c = counts.assign(Date=counts["Date"] + pd.Timedelta(days=shift))
        m = t[["Date", "Team"]].merge(c, on=["Date", "Team"], how="left")
        fill = t["n_out"].isna() & m["n_out"].notna()
        t.loc[fill, ["n_out", "n_doubtful"]] = m.loc[fill, ["n_out", "n_doubtful"]].to_numpy()
    matched = t["n_out"].notna().mean()
    t[["n_out", "n_doubtful"]] = t[["n_out", "n_doubtful"]].fillna(0)   # not listed = nobody out
    opp = t[["Date", "Team", "n_out"]].rename(columns={"Team": "Opponent", "n_out": "opp_out"})
    t = t.merge(opp, on=["Date", "Opponent"], how="left")
    t["opp_out"] = t["opp_out"].fillna(0)
    t["out_diff"] = t["n_out"] - t["opp_out"]   # > 0 = this team misses more players than the opponent

    print(f"\nSeasons {', '.join(API_SEASONS)}: {len(t)} team-matches; "
          f"{matched:.0%} have at least one listed injury/suspension")
    print(f"Average players out per team and match: {t['n_out'].mean():.1f}\n")
    print("Bet = this team to win. won vs market: does the market already price the injuries?")

    print("\nALL TEAMS by players out")
    for label, m in [("0-1 out", t["n_out"] <= 1), ("2-3 out", t["n_out"].between(2, 3)),
                     ("4-5 out", t["n_out"].between(4, 5)), ("6+ out", t["n_out"] >= 6)]:
        print(line(label, t[m]))
    print("\nALL TEAMS by difference with the opponent (own out - opponent out)")
    for label, m in [("3+ fewer out than opponent", t["out_diff"] <= -3),
                     ("about the same (-2..+2)", t["out_diff"].between(-2, 2)),
                     ("3+ more out than opponent", t["out_diff"] >= 3)]:
        print(line(label, t[m]))

    fav = t[t["mkt"] >= 0.65]
    print("\nSTRONG FAVOURITES (market >= 65%) by players out")
    for label, m in [("0-1 out", fav["n_out"] <= 1), ("2-3 out", fav["n_out"].between(2, 3)),
                     ("4+ out", fav["n_out"] >= 4)]:
        print(line(label, fav[m]))
    streak = fav[fav["win_streak"] >= 4]
    print("\nFAVOURITE + WIN STREAK 4+ (our best rule) by players out")
    for label, m in [("0-2 out", streak["n_out"] <= 2), ("3+ out", streak["n_out"] >= 3)]:
        print(line(label, streak[m]))

    print("\nPer season, 'won minus market' for teams with 3+ more out than the opponent:")
    worse = t[t["out_diff"] >= 3]
    for season, g in worse.groupby("Season"):
        print(f"  {season}: n={len(g):4d}  {100 * (g['won'].mean() - g['mkt'].mean()):+5.1f}pp")


if __name__ == "__main__":
    main()
