"""
totals.py - the same honest test as situations.py, but for OVER / UNDER 2.5 GOALS.

Each match gives two possible bets: "over 2.5" (3+ goals) and "under 2.5" (0-2 goals).
The rules below were written on 2026-12-01 BEFORE looking at any result. A rule is chosen
only on the old seasons (TRAIN) and then checked on the current season (TEST).

Run:  python totals.py      (needs data/features.csv)
Output: report in the terminal, data/totals_report.csv
"""
import numpy as np
import pandas as pd

from config import CURRENT_SEASON, DATA_DIR, FEATURES_FILE
from situations import judge, line, stats

REPORT_FILE = DATA_DIR / "totals_report.csv"

# Columns available: side ("over"/"under"), mkt (market chance of this side), goals_for (both teams'
# season goals scored per game, added), goals_against (both teams' goals conceded per game, added),
# shots (both teams' shots per game, last 10, added), sot (shots on target, added), league_goals (per game)
OVER = lambda t: t["side"] == "over"
UNDER = lambda t: t["side"] == "under"
TOTAL_RULES = {
    "over: market favourite (60%+)":           lambda t: OVER(t) & (t["mkt"] >= 0.60),
    "under: market favourite (55%+)":          lambda t: UNDER(t) & (t["mkt"] >= 0.55),
    "over: both attacks strong (3.4+ scored)": lambda t: OVER(t) & (t["goals_for"] >= 3.4),
    "over: both defences leaky (3.2+ let in)": lambda t: OVER(t) & (t["goals_against"] >= 3.2),
    "over: many shots (28+ together)":         lambda t: OVER(t) & (t["shots"] >= 28),
    "under: few shots on target (7- together)": lambda t: UNDER(t) & (t["sot"] <= 7),
    "under: both defences tight (2.0- let in)": lambda t: UNDER(t) & (t["goals_against"] <= 2.0),
    "under: low-scoring league (2.5- per game)": lambda t: UNDER(t) & (t["league_goals"] <= 2.5),
}
TOTAL_RULE_NAMES_BG = {
    "over: market favourite (60%+)": "Над 2.5: пазарът го очаква (60%+)",
    "under: market favourite (55%+)": "Под 2.5: пазарът го очаква (55%+)",
    "over: both attacks strong (3.4+ scored)": "Над 2.5: две силни атаки",
    "over: both defences leaky (3.2+ let in)": "Над 2.5: две слаби защити",
    "over: many shots (28+ together)": "Над 2.5: много удари",
    "under: few shots on target (7- together)": "Под 2.5: малко точни удари",
    "under: both defences tight (2.0- let in)": "Под 2.5: две силни защити",
    "under: low-scoring league (2.5- per game)": "Под 2.5: лига с малко голове",
}


def fair(df, a, b):
    """Two odds columns -> margin-free probability of the first one."""
    oa = pd.to_numeric(df[a], errors="coerce") if a in df else np.nan
    ob = pd.to_numeric(df[b], errors="coerce") if b in df else np.nan
    return (1 / oa) / (1 / oa + 1 / ob)


def total_rows(df):
    """Two rows per match (over 2.5 and under 2.5), with the market view and the inputs of the rules.
    Upcoming matches (no result) get won = NaN."""
    p_over = fair(df, "Avg>2.5", "Avg<2.5")
    bfe_over = fair(df, "BFEC>2.5", "BFEC<2.5")
    goals = df["FTHG"] + df["FTAG"]
    common = pd.DataFrame({
        "Season": df["Season"], "Date": df["Date"], "League": df["League"],
        "HomeTeam": df["HomeTeam"], "AwayTeam": df["AwayTeam"],
        "goals_for": df["h_gf"] + df["a_gf"], "goals_against": df["h_ga"] + df["a_ga"],
        "shots": df["h_shots_for"] + df["a_shots_for"], "sot": df["h_sot_for"] + df["a_sot_for"],
        "league_goals": df["league_goals_pg"],
    })
    rows = []
    for side, p, bfe, cols, won in (
            ("over", p_over, bfe_over, (">2.5",), goals > 2.5),
            ("under", 1 - p_over, 1 - bfe_over, ("<2.5",), goals < 2.5)):
        suffix = cols[0]
        rows.append(common.assign(
            side=side, mkt=p, bfe_close=bfe,
            odds_b365=pd.to_numeric(df.get(f"B365{suffix}"), errors="coerce"),
            odds_avg=pd.to_numeric(df.get(f"Avg{suffix}"), errors="coerce"),
            odds_max=pd.to_numeric(df.get(f"Max{suffix}"), errors="coerce"),
            won=np.where(goals.notna(), won, np.nan)))
    return pd.concat(rows, ignore_index=True)


def main():
    df = pd.read_csv(FEATURES_FILE, parse_dates=["Date"], dtype={"Season": str}, low_memory=False)
    t = total_rows(df).dropna(subset=["won", "mkt", "odds_b365", "odds_avg", "odds_max"])
    t["won"] = t["won"].astype(bool)
    train, test = t[t["Season"] != CURRENT_SEASON], t[t["Season"] == CURRENT_SEASON]
    print(f"OVER/UNDER 2.5 - TRAIN: {len(train) // 2} matches, TEST {CURRENT_SEASON}: {len(test) // 2} matches")
    print("won = how often this side happened, market = average-odds probability without margin\n")

    print("STEP 1 - all rules on TRAIN")
    report, passed = [], []
    for name, rule in TOTAL_RULES.items():
        s = stats(train[rule(train)])
        ok = bool(s["n"]) and judge(s)
        print(("PASS" if ok else "    ") + line(name, s))
        report.append(dict(rule=name, part="train", passed=ok, **s))
        passed += [name] if ok else []

    print(f"\nSTEP 2 - rules that passed, on TEST season {CURRENT_SEASON}")
    if not passed:
        print("  no rule passed on TRAIN")
    for name in passed:
        s = stats(test[TOTAL_RULES[name](test)])
        print("    " + line(name, s))
        report.append(dict(rule=name, part="test", passed=True, **s))

    if passed:
        print("\nSeason by season (won minus market, percentage points):")
        for name in passed:
            m = t[TOTAL_RULES[name](t)]
            per = m.groupby("Season").apply(lambda g: g["won"].mean() - g["mkt"].mean(), include_groups=False)
            print(f"  {name:42s} " + "  ".join(f"{s}:{v * 100:+5.1f}" for s, v in per.items()))
    pd.DataFrame(report).to_csv(REPORT_FILE, index=False)
    print(f"\nSaved {REPORT_FILE}")


if __name__ == "__main__":
    main()
