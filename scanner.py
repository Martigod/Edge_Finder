"""
scanner.py - finds UPCOMING matches that fit a proven "situation" rule (see situations.py)
and tells you which odds you need for the bet to have value.

Steps:
  1. gets the upcoming matches with current odds:
       - from The Odds API (fresh, many bookmakers incl. Pinnacle) if you have a key (see odds_api.py)
       - otherwise from football-data.co.uk (fixtures.csv, free, updated only a few times a week)
  2. builds streaks/form for every team from the played matches in data/matches.csv
  3. picks the rules that PASS on all played history (same test as situations.py)
  4. for each upcoming team that fits a rule: estimated win chance = market + the rule's historical
     extra, minus one standard error (to be careful). From that: the lowest odds that still give value.

Bulgarian bookmakers (Betano, Efbet, Winbet): The Odds API does not have them, so you type their odds in:
  1. run the scanner - it writes data/bg_odds_template.csv with this scan's picks and empty columns
     Betano, Efbet, Winbet (one row per pick; "need" = the lowest odds that still give value)
  2. save it as data/bg_odds.csv and type each bookmaker's odds for the picked TEAM TO WIN
     (leave empty if you did not check). Excel is fine - keep it as CSV.
  3. run the scanner again: the odds appear in the table, with "*" if they are high enough.
Rows are matched by HomeTeam, AwayTeam and Team - do not change those cells.
Add another bookmaker: add its name to BG_BOOKS below and a column with the same name in the file.

Run:  python download_data.py   (refresh results first, so streaks are up to date)
      python scanner.py
Output: table in the terminal, data/scanner_picks.csv (the picks), data/scanner_all.csv (every upcoming team)
NEVER bets by itself - it only gives a list to check by hand.
"""
import io
import sys

import numpy as np
import pandas as pd
import requests

from config import CURRENT_SEASON, DATA_DIR, LEAGUES, MATCHES_FILE, MIN_EDGE
from features import add_market_features, build_features
from odds_api import fetch_fixtures as fetch_odds_api, get_key
from situations import RULES, judge, stats, team_rows
from tracker import LOG_FILE, log_picks

FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
BG_FILE = DATA_DIR / "bg_odds.csv"                    # the odds YOU typed in
TEMPLATE_FILE = DATA_DIR / "bg_odds_template.csv"     # written by every scan, ready to fill in
BG_BOOKS = ["Betano", "Efbet", "Winbet"]              # bookmakers with a Bulgarian license you check by hand
PICKS_FILE = DATA_DIR / "scanner_picks.csv"
ALL_FILE = DATA_DIR / "scanner_all.csv"
MAX_PROB = 0.97   # never believe a win chance above this


def download_fixtures():
    response = requests.get(FIXTURES_URL, timeout=30,
                            headers={"User-Agent": "Mozilla/5.0 (personal football research script)"})
    response.raise_for_status()
    fx = pd.read_csv(io.BytesIO(response.content), encoding="utf-8-sig")
    fx = fx.loc[:, ~fx.columns.str.startswith("Unnamed")]
    fx = fx[fx["Div"].isin(LEAGUES)].copy()
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
    return fx


def get_fixtures():
    """Fresh odds from The Odds API when a key exists, else football-data's fixtures.csv."""
    if get_key():
        print("Odds source: The Odds API")
        fx = fetch_odds_api()
    else:
        print("Odds source: football-data.co.uk fixtures.csv (no Odds API key - see odds_api.py)")
        fx = download_fixtures()
    if fx.empty:
        return fx
    fx["League"] = fx["Div"]
    fx["Season"] = CURRENT_SEASON
    # the file has no results for upcoming matches; make sure these columns are empty
    for c in ["FTHG", "FTAG", "FTR"]:
        fx[c] = np.nan
    return fx


def add_bg_odds(picks):
    """Adds the odds you typed in data/bg_odds.csv (one column per bookmaker in BG_BOOKS).
    Also writes data/bg_odds_template.csv: this scan's picks with empty bookmaker columns
    (already filled where bg_odds.csv had a value). Copy it to bg_odds.csv and fill it in."""
    key_cols = ["HomeTeam", "AwayTeam", "Team"]
    picks["HomeTeam"] = np.where(picks["venue"] == "home", picks["Team"], picks["Opponent"])
    picks["AwayTeam"] = np.where(picks["venue"] == "home", picks["Opponent"], picks["Team"])
    for book in BG_BOOKS:
        picks[f"odds_{book.lower()}"] = np.nan

    if BG_FILE.exists():
        # sep=None: accepts both "," and ";" (Excel with Bulgarian settings saves with ";" and 1,36)
        typed = pd.read_csv(BG_FILE, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
        typed.columns = typed.columns.str.strip()
        missing_cols = [c for c in key_cols if c not in typed.columns]
        if missing_cols:
            print(f"Note: {BG_FILE} has no column(s) {missing_cols} - ignored. Start from {TEMPLATE_FILE}.")
        else:
            typed = typed.drop_duplicates(subset=key_cols, keep="last").set_index(key_cols)
            for i, r in picks.iterrows():
                k = (r["HomeTeam"], r["AwayTeam"], r["Team"])
                if k not in typed.index:
                    continue
                for book in BG_BOOKS:
                    if book in typed.columns:
                        value = str(typed.at[k, book]).strip().replace(",", ".")   # 1,36 -> 1.36
                        picks.at[i, f"odds_{book.lower()}"] = pd.to_numeric(value, errors="coerce")

    template = picks[["Date"] + key_cols].copy()
    template["Date"] = template["Date"].dt.strftime("%d.%m.%Y")
    template["need"] = picks["min_odds"].round(2)
    for book in BG_BOOKS:
        template[book] = picks[f"odds_{book.lower()}"]
    template.to_csv(TEMPLATE_FILE, index=False, encoding="utf-8-sig")  # utf-8-sig: opens fine in Excel
    return picks


def add_best_bookmaker(picks, fx):
    """Adds the name of the bookmaker with the best odds for the picked team (The Odds API only),
    and the best odds among bookmakers with a Bulgarian license (odds_bg, bg_book)."""
    picks["best_book"], picks["odds_bg"], picks["bg_book"] = "", np.nan, ""
    if "MaxBookH" not in fx.columns:
        return picks
    lookup = {(r.HomeTeam, r.AwayTeam): r for r in fx.itertuples()}
    for i, r in picks.iterrows():
        key = (r["Team"], r["Opponent"]) if r["venue"] == "home" else (r["Opponent"], r["Team"])
        if key in lookup:
            f, side = lookup[key], "H" if r["venue"] == "home" else "A"
            picks.at[i, "best_book"] = getattr(f, f"MaxBook{side}")
            picks.at[i, "odds_bg"] = getattr(f, f"MaxBG{side}")
            picks.at[i, "bg_book"] = getattr(f, f"MaxBGBook{side}")
    return picks


def main():
    matches = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    try:
        fx = get_fixtures()
    except Exception as error:
        sys.exit(f"Could not get upcoming matches: {error}")
    if fx.empty:
        print("No upcoming matches found.")
        return

    # drop fixtures that are already played (they are in matches.csv) or in the past
    played = set(zip(matches["Date"], matches["HomeTeam"], matches["AwayTeam"]))
    today = pd.Timestamp.today().normalize()
    fx = fx[[(d, h, a) not in played for d, h, a in zip(fx["Date"], fx["HomeTeam"], fx["AwayTeam"])]]
    fx = fx[fx["Date"] >= today]
    print(f"Upcoming matches: {len(fx)}"
          + (f" ({fx['Date'].min():%d.%m} - {fx['Date'].max():%d.%m})" if len(fx) else ""))
    if fx.empty:
        print("Nothing to scan. (football-data.co.uk usually adds the next round on Tuesday/Friday.)")
        return

    # Same feature/streak code as the backtest, so live numbers mean the same as tested numbers
    both = pd.concat([matches, fx], ignore_index=True)
    t = team_rows(add_market_features(build_features(both)))
    history = t[t["won"].notna()].dropna(subset=["mkt", "odds_b365", "odds_avg", "odds_max"]).copy()
    history["won"] = history["won"].astype(bool)
    upcoming = t[t["won"].isna() & t["mkt"].notna()].copy()

    # Rules that pass on ALL played history, with their extra win chance over the market
    rules = {}
    for name, rule in RULES.items():
        s = stats(history[rule(history)])
        if s["n"] and judge(s):
            se = np.sqrt(s["won"] * (1 - s["won"]) / s["n"])
            rules[name] = dict(n=s["n"], extra=s["won"] - s["mkt"] - se)   # careful estimate
    print("Rules in use: " + ("; ".join(f"{n} (+{r['extra']:.1%})" for n, r in rules.items()) or "none"))

    # For every upcoming team: the fitting rule with the biggest (careful) extra
    upcoming["rule"], upcoming["extra"] = "", 0.0
    for name, r in rules.items():
        fits = RULES[name](upcoming) & (r["extra"] > upcoming["extra"])
        upcoming.loc[fits, "rule"] = name
        upcoming.loc[fits, "extra"] = r["extra"]
    upcoming["p_est"] = np.minimum(upcoming["mkt"] + upcoming["extra"], MAX_PROB)
    # value when p_est - 1/odds >= MIN_EDGE  ->  odds >= 1 / (p_est - MIN_EDGE)
    upcoming["min_odds"] = 1.0 / (upcoming["p_est"] - MIN_EDGE)
    upcoming.to_csv(ALL_FILE, index=False)

    picks = upcoming[upcoming["rule"] != ""].sort_values(["Date", "extra"], ascending=[True, False]).copy()
    picks = add_bg_odds(picks)
    picks = add_best_bookmaker(picks, fx)
    if picks.empty:
        print("\nNo upcoming match fits a rule right now.")
        fav = upcoming[upcoming["mkt"] >= 0.55].sort_values("mkt", ascending=False)
        if len(fav):
            print("Closest candidates (favourites, for information only):")
            for r in fav.head(8).itertuples():
                print(f"  {r.Date:%d.%m} {r.League:4s} {r.Team:16s} vs {r.Opponent:16s} market {r.mkt:4.0%}"
                      f"  win streak {r.win_streak}")
        return

    print(f"\nPICKS - bet on the team to WIN only if the odds are at least 'need' "
          f"(gives >= {MIN_EDGE:.0%} edge by our estimate)")
    show_b365 = picks["odds_b365"].notna().any()   # The Odds API has no bet365 for our region
    show_api_bg = picks["odds_bg"].notna().any()   # a BG-licensed bookmaker inside The Odds API data
    print(f"  {'date':5s} {'lg':4s} {'team':16s} {'opponent':16s} {'venue':5s} {'market':>6s} {'ours':>5s}"
          f" {'need':>5s}" + (f" {'b365':>5s}" if show_b365 else "")
          + f" {'best':>5s}" + (f" {'BG lic':>6s}" if show_api_bg else "")
          + "".join(f" {b:>6s}" for b in BG_BOOKS) + f"  {'rule':24s} best odds at")
    for r in picks.itertuples():
        def mark(odds):  # "*" = these odds are good enough
            return "  -  " if np.isnan(odds) else f"{odds:4.2f}" + ("*" if odds >= r.min_odds else " ")
        rule = r.rule.split(" (")[0]   # shorter: drop the explanation in brackets
        print(f"  {r.Date:%d.%m} {r.League:4s} {r.Team:16s} {r.Opponent:16s} {r.venue:5s} {r.mkt:6.0%}"
              f" {r.p_est:5.0%} {r.min_odds:5.2f}" + (f" {mark(r.odds_b365)}" if show_b365 else "")
              + f" {mark(r.odds_max)}" + (f" {mark(r.odds_bg):>6s}" if show_api_bg else "")
              + "".join(f" {mark(getattr(r, 'odds_' + b.lower())):>6s}" for b in BG_BOOKS)
              + f"  {rule:24s} {r.best_book}" + (f"  (BG: {r.bg_book})" if show_api_bg and r.bg_book else ""))
    print("\n* = odds high enough.  market = average odds without margin, ours = market + the rule's careful extra.\n"
          "best = highest odds at a normal bookmaker (exchanges like Betfair are left out: their prices are before commission).\n"
          "BG lic = highest odds at a bookmaker with a Bulgarian license (list BG_LICENSED in odds_api.py).\n"
          f"{', '.join(BG_BOOKS)} = the odds you typed in {BG_FILE} (fill-in file: {TEMPLATE_FILE}).\n"
          "Odds change: always check the live price before deciding.")
    cols = ["Date", "League", "Team", "Opponent", "venue", "mkt", "p_est", "min_odds",
            "odds_b365", "odds_max", "best_book", "odds_bg", "bg_book"] + [f"odds_{b.lower()}" for b in BG_BOOKS] + ["win_streak", "form5_ppg", "shot_bal", "rule"]
    picks[cols].to_csv(PICKS_FILE, index=False)
    n_new, n_seen = log_picks(picks)
    print(f"History: {n_new} new pick(s) logged, {n_seen} updated in {LOG_FILE} (results: python tracker.py)")
    print(f"Saved {PICKS_FILE} and {ALL_FILE}")


if __name__ == "__main__":
    main()
