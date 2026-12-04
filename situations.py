"""
situations.py - tests simple "situation" rules such as
    "strong favourite that has won its last 4 games"
and checks whether such teams win MORE often than the bookmakers expect.

HONEST TESTING (important - otherwise you fool yourself):
  1. All rules are written down in RULES below BEFORE looking at the results.
  2. A rule is judged ("PASS") only on the old seasons (TRAIN).
  3. Only the rules that pass are then checked on the current season (TEST),
     which the selection never saw. That TEST result is the one to believe.
Trying many rules means some will look good by pure luck - that is why step 3 exists.

Every row below is "bet on this team to WIN" (home win or away win).

Run:  python situations.py      (needs data/features.csv from features.py)
Output: a report in the terminal, data/situations_report.csv, data/situations_test_bets.csv
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from config import CURRENT_SEASON, DATA_DIR, FEATURES_FILE

REPORT_FILE = DATA_DIR / "situations_report.csv"
TEST_BETS_FILE = DATA_DIR / "situations_test_bets.csv"

# A rule passes on TRAIN only if ALL of these hold:
MIN_TRAIN_BETS = 80     # enough matches to say anything
MIN_Z = 2.0             # win rate above the market's estimate by at least 2 standard errors
                        # (and a positive ROI at average odds, see judge())

# ---------------------------------------------------------------- the rules
# Each rule: name -> function that gets the table of team-matches and returns True/False per row.
# Columns available: mkt (market win probability), venue, win_streak, unbeaten, opp_lose_streak,
#   form5_ppg, shot_bal (shots for minus against, per game), rest_days, opp_rest_days,
#   xg_bal (xG for minus against, per game), xg_luck (goals minus xG per game: > 0 = lucky)
# The two xG rules were written on 2026-12-01, BEFORE any xG history existed: they can only be judged
# once Understat data for old seasons is downloaded (python xg.py). Until then they have 0 matches.
FAV = lambda t: t["mkt"] >= 0.65          # strong favourite: market gives 65% or more
RULES = {
    "fav65 (any strong favourite)":          lambda t: FAV(t),
    "fav75 (very strong favourite)":         lambda t: t["mkt"] >= 0.75,
    "fav65 + win streak 3+":                 lambda t: FAV(t) & (t["win_streak"] >= 3),
    "fav65 + win streak 4+":                 lambda t: FAV(t) & (t["win_streak"] >= 4),
    "fav65 + unbeaten 6+":                   lambda t: FAV(t) & (t["unbeaten"] >= 6),
    "fav65 + form 2.4+ pts/game (last 5)":   lambda t: FAV(t) & (t["form5_ppg"] >= 2.4),
    "fav65 + shot dominance 6+":             lambda t: FAV(t) & (t["shot_bal"] >= 6),
    "fav65 + win streak 3+ + shot dom. 6+":  lambda t: FAV(t) & (t["win_streak"] >= 3) & (t["shot_bal"] >= 6),
    "fav65 + opponent lost 3+ in a row":     lambda t: FAV(t) & (t["opp_lose_streak"] >= 3),
    "fav65 + 2+ more rest days than opp.":   lambda t: FAV(t) & (t["rest_days"] >= t["opp_rest_days"] + 2),
    "fav65 at home":                         lambda t: FAV(t) & (t["venue"] == "home"),
    "fav65 away":                            lambda t: FAV(t) & (t["venue"] == "away"),
    "fav55-65 + win streak 4+":              lambda t: t["mkt"].between(0.55, 0.65) & (t["win_streak"] >= 4),
    "any team + win streak 4+":              lambda t: t["win_streak"] >= 4,
    "underdog (<40%) + win streak 3+":       lambda t: (t["mkt"] < 0.40) & (t["win_streak"] >= 3),
    "fav65 + xG dominance 0.8+":             lambda t: FAV(t) & (t["xg_bal"] >= 0.8),
    "fav65 + win streak 3+ not lucky (xG)":  lambda t: FAV(t) & (t["win_streak"] >= 3) & (t["xg_luck"] <= 0.2),
}


# Rule names in Bulgarian, for what the user reads (app.py, tracker.py). The code keeps the English names.
RULE_NAMES_BG = {
    "fav65 (any strong favourite)": "Силен фаворит (65%+)",
    "fav75 (very strong favourite)": "Много силен фаворит (75%+)",
    "fav65 + win streak 3+": "Фаворит + 3+ поредни победи",
    "fav65 + win streak 4+": "Фаворит + 4+ поредни победи",
    "fav65 + unbeaten 6+": "Фаворит + 6+ мача без загуба",
    "fav65 + form 2.4+ pts/game (last 5)": "Фаворит + форма 2.4+ точки на мач",
    "fav65 + shot dominance 6+": "Фаворит + доминация по удари",
    "fav65 + win streak 3+ + shot dom. 6+": "Фаворит + 3+ победи + доминация по удари",
    "fav65 + opponent lost 3+ in a row": "Фаворит + съперникът с 3+ поредни загуби",
    "fav65 + 2+ more rest days than opp.": "Фаворит + 2+ дни повече почивка",
    "fav65 at home": "Фаворит домакин",
    "fav65 away": "Фаворит гост",
    "fav55-65 + win streak 4+": "Лек фаворит (55-65%) + 4+ победи",
    "any team + win streak 4+": "Всеки отбор + 4+ поредни победи",
    "underdog (<40%) + win streak 3+": "Аутсайдер (<40%) + 3+ поредни победи",
    "fav65 + xG dominance 0.8+": "Фаворит + xG доминация",
    "fav65 + win streak 3+ not lucky (xG)": "Фаворит + 3+ победи без късмет (xG)",
}

# ---------------------------------------------------------------- data
def fair_win_prob(df, cols):
    """Odds -> probabilities without the bookmaker margin. Returns (home, draw, away) columns."""
    odds = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    raw = 1.0 / odds
    return raw / raw.sum(axis=1, keepdims=True)


def team_rows(df):
    """Two rows per match: one for the home team, one for the away team.
    Streaks are counted from earlier matches only (we walk in date order and update AFTER).
    Upcoming matches (no result yet) get a row too, with won = NaN, and do not change any streak."""
    df = df.sort_values("Date", kind="stable").reset_index(drop=True)
    mkt = fair_win_prob(df, ["AvgH", "AvgD", "AvgA"])          # market view before the match
    bfe = fair_win_prob(df, ["BFECH", "BFECD", "BFECA"]) if "BFECH" in df.columns \
        else np.full((len(df), 3), np.nan)                     # sharp closing view (the judge)

    win_streak, unbeaten, lose_streak = defaultdict(int), defaultdict(int), defaultdict(int)
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        played = not np.isnan(r.y_result)
        result = int(r.y_result) if played else -1  # 0 = home win, 1 = draw, 2 = away win, -1 = not played
        for venue, team, opp, k, p in (("home", r.HomeTeam, r.AwayTeam, 0, "h"),
                                       ("away", r.AwayTeam, r.HomeTeam, 2, "a")):
            o = "a" if p == "h" else "h"
            rows.append({
                "Season": r.Season, "Date": r.Date, "League": r.League,
                "Team": team, "Opponent": opp, "venue": venue,
                "mkt": mkt[i, k], "bfe_close": bfe[i, k],
                "odds_b365": getattr(r, "B365H" if k == 0 else "B365A"),
                "odds_avg": getattr(r, "AvgH" if k == 0 else "AvgA"),
                "odds_max": getattr(r, "MaxH" if k == 0 else "MaxA"),
                "win_streak": win_streak[team], "unbeaten": unbeaten[team],
                "opp_lose_streak": lose_streak[opp],
                "form5_ppg": getattr(r, f"{p}_form5_ppg"),
                "shot_bal": getattr(r, f"{p}_shots_for") - getattr(r, f"{p}_shots_against"),
                "rest_days": getattr(r, f"{p}_rest_days"),
                "xg_bal": getattr(r, f"{p}_xg_for") - getattr(r, f"{p}_xg_against"),
                "xg_luck": getattr(r, f"{p}_xg_luck"),
                "opp_rest_days": getattr(r, f"{o}_rest_days"),
                "won": (result == k) if played else np.nan,
            })
        # ---- only now update the streaks with this result ----
        if not played:
            continue
        for team, k in ((r.HomeTeam, 0), (r.AwayTeam, 2)):
            won, lost = result == k, result == 2 - k
            win_streak[team] = win_streak[team] + 1 if won else 0
            unbeaten[team] = unbeaten[team] + 1 if not lost else 0
            lose_streak[team] = lose_streak[team] + 1 if lost else 0
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- statistics
def stats(t):
    """Numbers for one group of bets. ROI = profit per 1 unit staked."""
    n = len(t)
    if n == 0:
        return dict(n=0)
    won = t["won"].mean()
    se = np.sqrt(max(won * (1 - won), 1e-9) / n)
    def roi(col):
        return np.where(t["won"], t[col] - 1.0, -1.0).mean()
    return dict(
        n=n, won=won, mkt=t["mkt"].mean(),
        z=(won - t["mkt"].mean()) / se,                       # how many standard errors above the market
        roi_b365=roi("odds_b365"), roi_avg=roi("odds_avg"), roi_max=roi("odds_max"),
        ev_sharp=(t["bfe_close"] * t["odds_b365"] - 1.0).mean(),  # NaN where no Betfair odds
        roi_se=np.where(t["won"], t["odds_b365"] - 1.0, -1.0).std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
    )


def judge(s):
    return s["n"] >= MIN_TRAIN_BETS and s["z"] >= MIN_Z and s["roi_avg"] > 0


def line(name, s):
    if s["n"] == 0:
        return f"  {name:40s} no matches"
    ev = f"{s['ev_sharp']:+6.1%}" if np.isfinite(s["ev_sharp"]) else "   n/a"
    return (f"  {name:40s} n={s['n']:4d}  won={s['won']:5.1%}  market={s['mkt']:5.1%}  z={s['z']:+4.1f}"
            f"  ROI b365={s['roi_b365']:+6.1%} (+/-{s['roi_se']:.1%})  max={s['roi_max']:+6.1%}"
            f"  EV by Betfair={ev}")


# ---------------------------------------------------------------- main
def main():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    t = team_rows(df).dropna(subset=["won", "mkt", "odds_b365", "odds_avg", "odds_max"])
    t["won"] = t["won"].astype(bool)
    train = t[t["Season"] != CURRENT_SEASON]
    test = t[t["Season"] == CURRENT_SEASON]
    print(f"TRAIN: seasons {', '.join(sorted(train['Season'].unique()))} ({len(train)} team-matches)   "
          f"TEST: season {CURRENT_SEASON} ({len(test)} team-matches)")
    print("Every bet = this team to win.  won = how often it won, market = average-odds probability "
          "without margin,\nz = how many standard errors 'won' is above 'market'.\n")

    print(f"STEP 1 - all rules on TRAIN (PASS needs n>={MIN_TRAIN_BETS}, z>={MIN_Z}, ROI at average odds > 0)")
    report, passed = [], []
    for name, rule in RULES.items():
        s = stats(train[rule(train)])
        ok = judge(s) if s["n"] else False
        print(("PASS" if ok else "    ") + line(name, s))
        report.append(dict(rule=name, part="train", passed=ok, **s))
        if ok:
            passed.append(name)

    print(f"\nSTEP 2 - rules that passed, on TEST season {CURRENT_SEASON} (never used for choosing)")
    test_bets = []
    if not passed:
        print("  no rule passed on TRAIN")
    for name in passed:
        m = test[RULES[name](test)]
        s = stats(m)
        print("    " + line(name, s))
        report.append(dict(rule=name, part="test", passed=True, **s))
        test_bets.append(m.assign(Rule=name))

    print("\nHow to read it: 'won' vs 'market' is the real edge before the bookmaker's margin.\n"
          "ROI b365 = what you would have made at bet365 (stand-in for Betano), max = at the best odds on the market.\n"
          "'EV by Betfair' compares the bet365 odds with the sharp closing line. CAREFUL: for strong favourites\n"
          "Betfair itself is biased (it also underrates them), so here 'EV by Betfair' is too pessimistic.\n"
          "On one test season the +/- is large: a rule needs to stay positive season after season.")

    pd.DataFrame(report).to_csv(REPORT_FILE, index=False)
    if test_bets:
        cols = ["Rule", "Date", "League", "Team", "Opponent", "venue", "mkt", "odds_b365",
                "odds_max", "bfe_close", "win_streak", "form5_ppg", "shot_bal", "won"]
        pd.concat(test_bets)[cols].to_csv(TEST_BETS_FILE, index=False)
    print(f"\nSaved {REPORT_FILE}" + (f" and {TEST_BETS_FILE}" if test_bets else ""))

    # Stability: does each passed rule beat the market in EVERY training season?
    if passed:
        print("\nSeason by season (won minus market, in percentage points):")
        for name in passed:
            m = t[RULES[name](t)]
            per = m.groupby("Season").apply(lambda g: g["won"].mean() - g["mkt"].mean(), include_groups=False)
            print(f"  {name:40s} " + "  ".join(f"{s}:{v * 100:+5.1f}" for s, v in per.items()))


if __name__ == "__main__":
    main()
