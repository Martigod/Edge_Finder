"""
tracker.py - history of the scanner's picks and how they turned out.

scanner.py calls log_picks() on every run: each pick is added to data/picks_log.csv once
(the odds from the FIRST time it was seen = when you could have bet). Later scans only update the
"last_*" odds.

python tracker.py  ->  fills in results from data/matches.csv (run download_data.py first) and prints:
  - won vs expected: did the picks win as often as our estimate ("ours") said?
  - profit (1 unit per bet) at the best odds, for picks WITH value
  - CLV ("closing line value"): our odds vs the average odds just before kick-off.
    CLV > 0 means the market moved towards our pick after we saw it. Over many bets this is the most
    reliable sign of a real edge - it needs far fewer bets than profit, because it does not depend on luck.

NEVER bets by itself. The log is in data/ (not uploaded to GitHub).
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, MATCHES_FILE
from situations import RULE_NAMES_BG

LOG_FILE = DATA_DIR / "picks_log.csv"
KEY = ["Date", "HomeTeam", "AwayTeam", "Team"]

# The app's "Най-добър залог" per match (any market: 1X2, goals, BTTS, corners, cards), logged by app.py.
# One row per match: the FIRST best bet seen (= when you could have bet) is kept.
BEST_LOG_FILE = DATA_DIR / "best_bets_log.csv"
BEST_KEY = ["Date", "HomeTeam", "AwayTeam"]


def read_log():
    if not LOG_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(LOG_FILE, parse_dates=["Date", "first_seen", "last_seen"], encoding="utf-8-sig")


def log_picks(picks):
    """Add this scan's picks to the log (new ones) or refresh them (already logged ones)."""
    now = pd.Timestamp.now().floor("min")
    new = pd.DataFrame({
        "Date": picks["Date"].dt.normalize(), "HomeTeam": picks["HomeTeam"], "AwayTeam": picks["AwayTeam"],
        "Team": picks["Team"], "League": picks["League"], "venue": picks["venue"], "rule": picks["rule"],
        "market": picks["mkt"].round(4), "ours": picks["p_est"].round(4), "need": picks["min_odds"].round(3),
        "avg_odds": picks["odds_avg"], "best_odds": picks["odds_max"], "best_book": picks["best_book"],
        "first_seen": now, "last_seen": now,
        "last_best_odds": picks["odds_max"],
    })

    log = read_log()
    if log.empty:
        log, n_new, n_seen = new, len(new), 0
    else:
        old, fresh = log.set_index(KEY), new.set_index(KEY)
        seen = fresh.index.isin(old.index)
        # seen before: keep the FIRST odds (when you could have bet), refresh only these columns
        refresh = ["last_seen", "last_best_odds"]
        old.loc[fresh.index[seen], refresh] = fresh.loc[seen, refresh].to_numpy()
        log = pd.concat([old, fresh[~seen]]).reset_index()
        n_new, n_seen = int((~seen).sum()), int(seen.sum())
    log = log.sort_values(["Date", "League", "HomeTeam"])
    log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    return n_new, n_seen


def log_best(best):
    """Adds new best bets (DataFrame with BEST_KEY + market columns) to BEST_LOG_FILE. Returns how many were new."""
    if best.empty:
        return 0
    best = best.assign(Date=pd.to_datetime(best["Date"]).dt.normalize(), first_seen=pd.Timestamp.now().floor("min"))
    if BEST_LOG_FILE.exists():
        old = pd.read_csv(BEST_LOG_FILE, parse_dates=["Date", "first_seen"], encoding="utf-8-sig")
        known = set(zip(old["Date"], old["HomeTeam"], old["AwayTeam"]))
        new = best[[k not in known for k in zip(best["Date"], best["HomeTeam"], best["AwayTeam"])]]
        log = pd.concat([old, new], ignore_index=True)
    else:
        new, log = best, best
    log.sort_values(["Date", "League", "HomeTeam"]).to_csv(BEST_LOG_FILE, index=False, encoding="utf-8-sig")
    return len(new)


def bet_result(code, line, x):
    """Result of one bet from a played match x: 1 = won, 0 = lost, 0.5 = stake back (whole line hit exactly),
    NaN = the numbers needed are missing. Cards = yellow + red cards of both teams."""
    hg, ag = x["FTHG"], x["FTAG"]
    totals = {"goals": hg + ag, "corners": x.get("HC", np.nan) + x.get("AC", np.nan),
              "cards": x.get("HY", np.nan) + x.get("AY", np.nan) + x.get("HR", np.nan) + x.get("AR", np.nan)}
    if code in ("H", "D", "A"):
        return float({"H": hg > ag, "D": hg == ag, "A": hg < ag}[code])
    if code in ("btts_yes", "btts_no"):
        both = hg > 0 and ag > 0
        return float(both if code == "btts_yes" else not both)
    kind, side = code.rsplit("_", 1)
    total = totals.get(kind, np.nan)
    if pd.isna(total) or pd.isna(line):
        return np.nan
    if total == line:
        return 0.5
    return float(total > line if side == "over" else total < line)


def settle_best(log):
    """Fills result, score and profit (1 unit at the logged odds) for played matches."""
    m = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], low_memory=False)
    for c in ["result", "home_goals", "away_goals", "profit"]:
        log[c] = np.nan
    for i, r in log.iterrows():
        g = m[(m["HomeTeam"] == r["HomeTeam"]) & (m["AwayTeam"] == r["AwayTeam"])
              & ((m["Date"] - r["Date"]).abs() <= pd.Timedelta(days=1))]
        if g.empty or pd.isna(g.iloc[0]["FTHG"]):
            continue
        x = g.iloc[0]
        res = bet_result(r["code"], r.get("line", np.nan), x)
        log.at[i, "home_goals"], log.at[i, "away_goals"] = x["FTHG"], x["FTAG"]
        log.at[i, "result"] = res
        if pd.notna(res):
            # won: odds - 1, lost: -1, stake back: 0
            log.at[i, "profit"] = r["odds"] - 1 if res == 1 else -1.0 if res == 0 else 0.0
    return log


def read_best():
    if not BEST_LOG_FILE.exists():
        return pd.DataFrame()
    return pd.read_csv(BEST_LOG_FILE, parse_dates=["Date", "first_seen"], encoding="utf-8-sig")


def settle(log):
    """Adds result, score, closing odds and CLV from data/matches.csv (matches already played)."""
    m = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], low_memory=False)
    for c in ["won", "home_goals", "away_goals", "closing_avg", "clv"]:
        log[c] = np.nan
    for i, r in log.iterrows():
        g = m[(m["HomeTeam"] == r["HomeTeam"]) & (m["AwayTeam"] == r["AwayTeam"])
              & ((m["Date"] - r["Date"]).abs() <= pd.Timedelta(days=1))]
        if g.empty or pd.isna(g.iloc[0]["FTHG"]):
            continue
        x = g.iloc[0]
        home = r["Team"] == r["HomeTeam"]
        log.at[i, "won"] = float(x["FTHG"] > x["FTAG"]) if home else float(x["FTAG"] > x["FTHG"])
        log.at[i, "home_goals"], log.at[i, "away_goals"] = x["FTHG"], x["FTAG"]
        closing = x.get("AvgCH" if home else "AvgCA", np.nan)
        log.at[i, "closing_avg"] = closing
        if pd.notna(closing) and pd.notna(r["avg_odds"]):
            log.at[i, "clv"] = r["avg_odds"] / closing - 1   # > 0: the price shortened after we saw it
    return log


def profit(odds, won):
    return np.where(won == 1, odds - 1.0, -1.0)


def summary(label, g):
    """One line: picks, wins vs our expectation, CLV."""
    done = g[g["won"].notna()]
    if done.empty:
        return f"  {label:34s} препоръки={len(g):3d}  още няма изиграни"
    clv = done["clv"].dropna()
    return (f"  {label:34s} препоръки={len(g):3d}  изиграни={len(done):3d}  спечелени={done['won'].mean():5.1%}"
            f"  очаквахме={done['ours'].mean():5.1%}  пазарът={done['market'].mean():5.1%}"
            + (f"  CLV={clv.mean():+5.1%} (+/-{clv.std(ddof=1) / np.sqrt(len(clv)):.1%})" if len(clv) > 1 else ""))


def betting_line(label, g, odds_col):
    """Profit of 1 unit on every played pick in g at the odds in odds_col."""
    done = g[g["won"].notna() & g[odds_col].notna()]
    if done.empty:
        return f"  {label:34s} още няма изиграни залози"
    p = profit(done[odds_col].to_numpy(dtype=float), done["won"].to_numpy())
    se = p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else float("nan")
    return (f"  {label:34s} залози={len(p):3d}  спечелени={done['won'].mean():5.1%}  ср. коеф.={done[odds_col].mean():4.2f}"
            f"  печалба={p.sum():+6.2f} ед.  доходност={p.mean():+6.1%} (+/-{se:.1%})")


def main():
    log = read_log()
    if log.empty:
        print(f"Още няма записани препоръки ({LOG_FILE}). Пусни първо python scanner.py.")
        return
    log = settle(log)
    log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    best = read_best()
    if not best.empty:
        best = settle_best(best)
        best.to_csv(BEST_LOG_FILE, index=False, encoding="utf-8-sig")
        done = best[best["profit"].notna()]
        print(f"Най-добри залози (от приложението): {len(best)} записани, {len(done)} изиграни"
              + (f", печалба {done['profit'].sum():+.2f} ед." if len(done) else ""))

    value_best = log[log["best_odds"] >= log["need"]]

    print(f"Записани препоръки: {len(log)}  ({log['Date'].min():%d.%m.%Y} - {log['Date'].max():%d.%m.%Y}), "
          f"изиграни: {int(log['won'].notna().sum())}")
    print("\nПЕЧЕЛЯТ ЛИ ТОЛКОВА ЧЕСТО, КОЛКОТО КАЗАХМЕ? (очаквахме = нашата оценка, пазарът = средните коефициенти)")
    print(summary("всички препоръки", log))
    for rule, g in log.groupby("rule"):
        print(summary(RULE_NAMES_BG.get(rule, rule), g))

    print("\nПО 1 ЕДИНИЦА САМО НА ПРЕПОРЪКИТЕ СЪС СТОЙНОСТ (коефициент >= нужния)")
    print(betting_line("при най-добрия коефициент", value_best, "best_odds"))

    print("\nКак да се чете: при десетки залози печалбата е най-вече късмет. Гледай 'спечелени' срещу 'очаквахме'\n"
          "и CLV: CLV > 0 средно след 50+ препоръки = виждаме стойността преди пазара - най-ранният честен знак.")
    print(f"\nЦелият списък: {LOG_FILE}")


if __name__ == "__main__":
    main()
