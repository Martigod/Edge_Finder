"""
tracker.py - history of the scanner's picks and how they turned out.

scanner.py calls log_picks() on every run: each pick is added to data/picks_log.csv once
(the odds from the FIRST time it was seen = when you could have bet). Later scans only update the
"last_*" odds and fill in Betano/Efbet/Winbet odds you typed in afterwards.

python tracker.py  ->  fills in results from data/matches.csv (run download_data.py first) and prints:
  - won vs expected: did the picks win as often as our estimate ("ours") said?
  - profit (1 unit per bet) at the best odds and at Bulgarian bookmakers' odds, for picks WITH value
  - CLV ("closing line value"): our odds vs the average odds just before kick-off.
    CLV > 0 means the market moved towards our pick after we saw it. Over many bets this is the most
    reliable sign of a real edge - it needs far fewer bets than profit, because it does not depend on luck.

NEVER bets by itself. The log is in data/ (not uploaded to GitHub).
"""
import numpy as np
import pandas as pd

from config import DATA_DIR, MATCHES_FILE

LOG_FILE = DATA_DIR / "picks_log.csv"
KEY = ["Date", "HomeTeam", "AwayTeam", "Team"]
BG_BOOKS = ["Betano", "Efbet", "Winbet"]   # same names as in scanner.py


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
    for book in BG_BOOKS:
        new[book] = picks[f"odds_{book.lower()}"]

    log = read_log()
    if log.empty:
        log, n_new, n_seen = new, len(new), 0
    else:
        old, fresh = log.set_index(KEY), new.set_index(KEY)
        seen = fresh.index.isin(old.index)
        # seen before: keep the FIRST odds (when you could have bet), refresh only these columns
        old.loc[fresh.index[seen], ["last_seen", "last_best_odds"]] =             fresh.loc[seen, ["last_seen", "last_best_odds"]].to_numpy()
        for book in BG_BOOKS:   # odds you typed in later
            typed = fresh.loc[seen, book].dropna()
            old.loc[typed.index, book] = typed.to_numpy()
        log = pd.concat([old, fresh[~seen]]).reset_index()
        n_new, n_seen = int((~seen).sum()), int(seen.sum())
    log = log.sort_values(["Date", "League", "HomeTeam"])
    log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")
    return n_new, n_seen


def settle(log):
    """Adds result, closing odds and CLV from data/matches.csv (matches already played)."""
    m = pd.read_csv(MATCHES_FILE, parse_dates=["Date"], low_memory=False)
    for c in ["won", "closing_avg", "clv"]:
        log[c] = np.nan
    for i, r in log.iterrows():
        g = m[(m["HomeTeam"] == r["HomeTeam"]) & (m["AwayTeam"] == r["AwayTeam"])
              & ((m["Date"] - r["Date"]).abs() <= pd.Timedelta(days=1))]
        if g.empty or pd.isna(g.iloc[0]["FTHG"]):
            continue
        x = g.iloc[0]
        home = r["Team"] == r["HomeTeam"]
        log.at[i, "won"] = float(x["FTHG"] > x["FTAG"]) if home else float(x["FTAG"] > x["FTHG"])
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
        return f"  {label:34s} picks={len(g):3d}  none played yet"
    clv = done["clv"].dropna()
    return (f"  {label:34s} picks={len(g):3d}  played={len(done):3d}  won={done['won'].mean():5.1%}"
            f"  expected={done['ours'].mean():5.1%}  market={done['market'].mean():5.1%}"
            + (f"  CLV={clv.mean():+5.1%} (+/-{clv.std(ddof=1) / np.sqrt(len(clv)):.1%})" if len(clv) > 1 else ""))


def betting_line(label, g, odds_col):
    """Profit of 1 unit on every played pick in g at the odds in odds_col."""
    done = g[g["won"].notna() & g[odds_col].notna()]
    if done.empty:
        return f"  {label:34s} no played bets"
    p = profit(done[odds_col].to_numpy(dtype=float), done["won"].to_numpy())
    se = p.std(ddof=1) / np.sqrt(len(p)) if len(p) > 1 else float("nan")
    return (f"  {label:34s} bets={len(p):3d}  won={done['won'].mean():5.1%}  avg odds={done[odds_col].mean():4.2f}"
            f"  profit={p.sum():+6.2f} units  ROI={p.mean():+6.1%} (+/-{se:.1%})")


def main():
    log = read_log()
    if log.empty:
        print(f"No picks logged yet ({LOG_FILE}). Run python scanner.py first.")
        return
    log = settle(log)
    log.to_csv(LOG_FILE, index=False, encoding="utf-8-sig")

    log["bg_best"] = log[BG_BOOKS].max(axis=1)
    value_best = log[log["best_odds"] >= log["need"]]
    value_bg = log[log["bg_best"] >= log["need"]]

    print(f"Picks logged: {len(log)}  ({log['Date'].min():%d.%m.%Y} - {log['Date'].max():%d.%m.%Y}), "
          f"played: {int(log['won'].notna().sum())}")
    print("\nDID THE PICKS WIN AS OFTEN AS WE SAID? (expected = our estimate, market = average odds)")
    print(summary("all picks", log))
    for rule, g in log.groupby("rule"):
        print(summary(rule, g))

    print("\nBETTING 1 UNIT ONLY ON PICKS WITH VALUE (odds >= need)")
    print(betting_line("at the best odds (any bookmaker)", value_best, "best_odds"))
    print(betting_line("at the best Bulgarian odds", value_bg.assign(o=value_bg["bg_best"]), "o"))
    for book in BG_BOOKS:
        g = log[log[book] >= log["need"]]
        if len(g):
            print(betting_line(f"  at {book}", g, book))

    print("\nHow to read it: with tens of bets, profit is mostly luck. Watch 'won' vs 'expected' and CLV:\n"
          "CLV > 0 on average over 50+ picks = we see value before the market does - the best early sign.")
    print(f"\nFull list: {LOG_FILE}")


if __name__ == "__main__":
    main()
