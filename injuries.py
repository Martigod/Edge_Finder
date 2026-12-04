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

Two ways to count missing players:
  - all players listed as out (a missing reserve counts the same as a missing star)
  - only STARTERS: players who started at least STARTER_SHARE of their team's league games that season
    (from /players, downloaded only for teams that were strong favourites, ~200 requests = 2 days of the
    free limit; the download stops at the daily limit and continues where it left off on the next run).
    Note: "starter" uses the whole season's starts, so it peeks a little at later games of that season -
    fine for this check, but not something a live bet could know.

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
PLAYERS_URL = "https://v3.football.api-sports.io/players"
MAX_PAGES = 3              # free plan allows page 1-3 only
STARTER_SHARE = 0.40       # started >= 40% of the league games -> starter
MIN_FAV_GAMES = 5          # download players only for team-seasons with 5+ games as a strong favourite
LEAGUE_GAMES = {"E0": 38, "SP1": 38, "I1": 38, "D1": 34, "F1": 38}   # Ligue 1 has 34 from 2023/24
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


def players_file(team_id, season, page):
    return RAW_DIR / f"players_{team_id}_{season}_p{page}.json"


def download_players(key, team_seasons):
    """Player season stats for (api team id, season) pairs, page by page. Stops at the daily limit."""
    todo = 0
    for team_id, season in team_seasons:
        page, total = 1, 1
        while page <= total:
            path = players_file(team_id, season, page)
            if path.exists():
                total = min(json.loads(path.read_text(encoding="utf-8"))["paging"]["total"], MAX_PAGES)
                page += 1
                continue
            r = requests.get(PLAYERS_URL, headers={"x-apisports-key": key}, timeout=60,
                             params={"team": team_id, "season": API_SEASONS[season], "page": page})
            data = r.json()
            if data.get("errors"):
                print(f"STOP  players download: {data['errors']}  - run again tomorrow, it continues from here")
                return False
            path.write_text(json.dumps({"paging": data["paging"], "response": data["response"]}), encoding="utf-8")
            # free plan: at most 3 pages (60 players) - enough for almost every squad
            total = min(data["paging"]["total"], MAX_PAGES)
            left = int(r.headers.get("x-ratelimit-requests-remaining", 99))
            todo += 1
            page += 1
            time.sleep(7)   # max 10 requests per minute
            if left <= 1:
                print(f"STOP  daily limit reached after {todo} requests - run again tomorrow, it continues from here")
                return False
    print(f"Players: all {len(team_seasons)} team-seasons downloaded ({todo} new requests)")
    return True


def starters(team_seasons, league_of):
    """Set of (api player id, season) for players who started >= STARTER_SHARE of their league games."""
    out = set()
    for team_id, season in team_seasons:
        page = 1
        while players_file(team_id, season, page).exists():
            data = json.loads(players_file(team_id, season, page).read_text(encoding="utf-8"))
            for p in data["response"]:
                for st in p["statistics"]:
                    if st["league"]["id"] != API_LEAGUES[league_of[(team_id, season)]]:
                        continue   # only domestic league games (not cups or Europe)
                    games = 34 if league_of[(team_id, season)] == "F1" and season != "2223"                         else LEAGUE_GAMES[league_of[(team_id, season)]]
                    if (st["games"]["lineups"] or 0) >= STARTER_SHARE * games:
                        out.add((p["player"]["id"], season))
            page += 1
    return out


def injury_counts(features, starter_set=None):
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
                season = path.stem.split("_")[-1]
                rows.append({"Date": pd.Timestamp(x["fixture"]["date"]).tz_convert(None).normalize(),
                             "Team": team, "player": x["player"]["id"],
                             "out": x["player"]["type"] == "Missing Fixture",
                             "starter": starter_set is not None and (x["player"]["id"], season) in starter_set})
    if unknown:
        print("Unknown team names (skipped) - add to TEAM_NAMES in injuries.py:", ", ".join(sorted(unknown)))
    inj = pd.DataFrame(rows).drop_duplicates(["Date", "Team", "player"])
    return (inj.groupby(["Date", "Team"])
               .agg(n_out=("out", "sum"), n_doubtful=("out", lambda s: (~s).sum()),
                    n_starters_out=("starter", lambda s: (s & inj.loc[s.index, "out"]).sum()))
               .reset_index())


def api_team_ids(features):
    """(football-data team name, season) -> (API-Football team id, league), from the injury files."""
    ids = {}
    for league in LEAGUES:
        known = set(features.loc[features["League"] == league, "HomeTeam"])
        match_name = make_name_matcher(known)
        for path in sorted(RAW_DIR.glob(f"injuries_{league}_*.json")):
            season = path.stem.split("_")[-1]
            for x in json.loads(path.read_text(encoding="utf-8")):
                team = TEAM_NAMES.get(x["team"]["name"]) or match_name(x["team"]["name"])
                if team:
                    ids[(team, season)] = (x["team"]["id"], league)
    return ids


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

    # Starters: player stats only for team-seasons with MIN_FAV_GAMES+ games as a strong favourite
    fav_games = t[t["mkt"] >= 0.65].groupby(["Team", "Season"]).size()
    ids = api_team_ids(features)
    chosen = [ids[k] + (k[1],) for k in fav_games[fav_games >= MIN_FAV_GAMES].index if k in ids]
    team_seasons = [(team_id, season) for team_id, league, season in chosen]
    league_of = {(team_id, season): league for team_id, league, season in chosen}
    complete = download_players(key, team_seasons) if key else False
    starter_set = starters(team_seasons, league_of)
    have_players = {ts for ts in team_seasons if players_file(*ts, 1).exists()}
    players_ok = {k for k in fav_games.index if k in ids and (ids[k][0], k[1]) in have_players}

    counts = injury_counts(features, starter_set)
    # injury dates can differ from football-data by a day (time zones): try the same day, then +-1
    t = t.reset_index(drop=True)
    cols = ["n_out", "n_doubtful", "n_starters_out"]
    for c in cols:
        t[c] = np.nan
    for shift in (0, 1, -1):
        c = counts.assign(Date=counts["Date"] + pd.Timedelta(days=shift))
        m = t[["Date", "Team"]].merge(c, on=["Date", "Team"], how="left")
        fill = t["n_out"].isna() & m["n_out"].notna()
        t.loc[fill, cols] = m.loc[fill, cols].to_numpy()
    matched = t["n_out"].notna().mean()
    t[cols] = t[cols].fillna(0)   # not listed = nobody out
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

    # ---- the same, counting only STARTERS out (only teams whose player stats are downloaded)
    fav_p = fav[[(tm, se) in players_ok for tm, se in zip(fav["Team"], fav["Season"])]]
    print(f"\nSTRONG FAVOURITES by STARTERS out (starter = started {STARTER_SHARE:.0%}+ of league games)"
          + ("" if complete else "  - PARTIAL: player download not finished, run again tomorrow"))
    print(f"  ({len(fav_p)} of {len(fav)} favourite games covered; "
          f"{len(starter_set)} starter-seasons; avg starters out {fav_p['n_starters_out'].mean():.2f})")
    for label, m in [("0 starters out", fav_p["n_starters_out"] == 0),
                     ("1 starter out", fav_p["n_starters_out"] == 1),
                     ("2+ starters out", fav_p["n_starters_out"] >= 2)]:
        print(line(label, fav_p[m]))
    print("  ...and with all players out, for the same games (to compare):")
    for label, m in [("0-1 out", fav_p["n_out"] <= 1), ("2-3 out", fav_p["n_out"].between(2, 3)),
                     ("4+ out", fav_p["n_out"] >= 4)]:
        print(line(label, fav_p[m]))
    streak_p = fav_p[fav_p["win_streak"] >= 4]
    print("  FAVOURITE + WIN STREAK 4+ by starters out:")
    for label, m in [("0 starters out", streak_p["n_starters_out"] == 0),
                     ("1+ starters out", streak_p["n_starters_out"] >= 1)]:
        print(line(label, streak_p[m]))
    if len(fav_p):
        print("  Per season, favourites 'won minus market':")
        for season, g in fav_p.groupby("Season"):
            parts = []
            for label, m in [("0 starters out", g["n_starters_out"] == 0), ("1+ out", g["n_starters_out"] >= 1)]:
                x = g[m]
                if len(x):
                    parts.append(f"{label} n={len(x)} {100 * (x['won'].mean() - x['mkt'].mean()):+.1f}pp")
            print(f"    {season}: " + "   ".join(parts))

    print("\nPer season, 'won minus market' for teams with 3+ more out than the opponent:")
    worse = t[t["out_diff"] >= 3]
    for season, g in worse.groupby("Season"):
        print(f"  {season}: n={len(g):4d}  {100 * (g['won'].mean() - g['mkt'].mean()):+5.1f}pp")


if __name__ == "__main__":
    main()
