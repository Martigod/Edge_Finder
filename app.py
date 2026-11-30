"""
app.py - Edge_Finder in the browser (Streamlit).

Run:   python -m streamlit run app.py
It opens http://localhost:8501 in your browser. Stop it with Ctrl+C in the terminal.

Three tabs:
  Препоръки - the last scan: which teams fit a rule and which odds you need
  История   - every pick so far and how it turned out (won vs expected, CLV, profit)
  Правила   - the situation rules and how they did on old seasons and on this season
The buttons on the left run the same scripts as the terminal (download_data, features, scanner, tracker,
situations). Their printed output is shown under "Подробности".
"""
import contextlib
import io
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import download_data
import features
import scanner
import situations
import tracker
from config import DATA_DIR, MIN_EDGE
from odds_api import CREDITS_FILE, get_key

LEAGUE_NAMES = {"E0": "Англия", "SP1": "Испания", "D1": "Германия", "I1": "Италия", "F1": "Франция"}
RULE_NAMES = {   # rule names in Bulgarian (the code keeps the English ones)
    "fav65 (any strong favourite)": "Силен фаворит (65%+)",
    "fav65 + win streak 4+": "Фаворит + 4+ поредни победи",
    "fav65 + win streak 3+": "Фаворит + 3+ поредни победи",
    "fav65 + form 2.4+ pts/game (last 5)": "Фаворит + форма 2.4+ т. на мач",
    "fav65 + shot dominance 6+": "Фаворит + доминация по удари",
    "fav65 at home": "Фаворит домакин",
}
SERIES_COLOR = "#257de0"   # one series -> categorical slot 1 of the default chart palette

st.set_page_config(page_title="Edge_Finder", page_icon="⚽", layout="wide")


def run(func):
    """Runs a script's main() and returns what it printed (shown under 'Подробности')."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            func()
        except SystemExit as stop:          # scripts use sys.exit("message") for clear errors
            print(stop)
    return out.getvalue()


def file_time(path):
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y %H:%M") if path.exists() else "никога"


def rule_bg(name):
    return RULE_NAMES.get(name, name)


# ---------------------------------------------------------------- sidebar: actions
with st.sidebar:
    st.title("⚽ Edge_Finder")
    st.caption("Стойностни залози за победа на фаворит. Само препоръки – никога не залага сам.")

    st.subheader("1. Обнови данните")
    st.caption(f"Резултати и признаци. Последно: {file_time(features.FEATURES_FILE)}")
    if st.button("Свали резултатите", width="stretch"):
        with st.status("Свалям резултатите и пресмятам признаците…", expanded=False) as box:
            log = run(download_data.main) + run(features.main)
            box.update(label="Данните са обновени", state="complete")
        st.session_state["log"] = log

    st.subheader("2. Сканирай")
    credits = CREDITS_FILE.read_text(encoding="utf-8").strip() if CREDITS_FILE.exists() else "?"
    if get_key():
        st.caption(f"The Odds API: остават **{credits}** кредита (5 на сканиране)")
    else:
        st.caption("Няма ключ за The Odds API – ползва fixtures.csv от football-data")
    if st.button("Сканирай предстоящите мачове", type="primary", width="stretch"):
        with st.status("Сканирам…", expanded=False) as box:
            st.session_state["log"] = run(scanner.main)
            box.update(label="Сканирането приключи", state="complete")

    st.subheader("3. Резултати")
    if st.button("Попълни резултатите в историята", width="stretch"):
        with st.status("Попълвам резултатите…", expanded=False) as box:
            st.session_state["log"] = run(tracker.main)
            box.update(label="Историята е обновена", state="complete")

    if st.session_state.get("log"):
        with st.expander("Подробности (какво написаха скриптовете)"):
            st.code(st.session_state["log"], language=None)

tab_picks, tab_history, tab_rules = st.tabs(["Препоръки", "История", "Правила"])

# ---------------------------------------------------------------- tab 1: picks of the last scan
with tab_picks:
    st.header("Препоръки от последното сканиране")
    if not scanner.PICKS_FILE.exists():
        st.info("Още няма сканиране. Натисни **Сканирай предстоящите мачове** вляво.")
    else:
        picks = pd.read_csv(scanner.PICKS_FILE, parse_dates=["Date"])
        st.caption(f"Сканирано на {file_time(scanner.PICKS_FILE)}. Залог = **победа на отбора**. "
                   f"Стойност има, ако коефициентът е поне колкото „Трябва“ (≥ {MIN_EDGE:.0%} предимство по нашата оценка).")
        upcoming = picks[picks["Date"] >= pd.Timestamp.today().normalize()].copy()
        if upcoming.empty:
            st.info("Мачовете от последното сканиране вече са изиграни. Сканирай отново.")
        else:
            upcoming["value"] = upcoming["odds_max"] >= upcoming["min_odds"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Препоръки", len(upcoming))
            c2.metric("Със стойност сега", int(upcoming["value"].sum()))
            c3.metric("Най-близо до стойност",
                      f"{(upcoming['odds_max'] - upcoming['min_odds']).max():+.2f}",
                      help="Най-добър коефициент минус нужния. Над 0 = има стойност.")

            show = pd.DataFrame({
                "Дата": upcoming["Date"].dt.strftime("%d.%m"),
                "Лига": upcoming["League"].map(LEAGUE_NAMES),
                "Залог (победа)": upcoming["Team"],
                "Срещу": upcoming["Opponent"],
                "": np.where(upcoming["venue"] == "home", "домакин", "гост"),
                "Пазар": upcoming["mkt"] * 100,          # as 0-100, so the column can show "68%"
                "Наша оценка": upcoming["p_est"] * 100,
                "Трябва": upcoming["min_odds"],
                "Най-добър": upcoming["odds_max"],
                "Къде": upcoming["best_book"].fillna(""),
                "Стойност": np.where(upcoming["value"], "✓ да", "—"),
                "Серия": upcoming["win_streak"].astype(int),
                "Правило": upcoming["rule"].map(rule_bg),
            })
            only_value = st.toggle("Само със стойност", value=False)
            if only_value:
                show = show[upcoming["value"].to_numpy()]
            st.dataframe(
                show, hide_index=True, width="stretch",
                column_config={
                    "Пазар": st.column_config.NumberColumn(format="%.0f%%", help="Шанс по средните коефициенти, без марж"),
                    "Наша оценка": st.column_config.NumberColumn(format="%.0f%%", help="Пазар + историческото предимство на правилото (предпазливо)"),
                    "Трябва": st.column_config.NumberColumn(format="%.2f", help="Най-ниският коефициент, при който залогът има стойност"),
                    "Най-добър": st.column_config.NumberColumn(format="%.2f", help="Най-високият коефициент при обикновен букмейкър"),
                },
            )
            st.caption("Провери коефициента при твоя букмейкър: ако е поне колкото „Трябва“, залогът има стойност. "
                       "Коефициентите се менят – гледай живата цена преди решение.")

# ---------------------------------------------------------------- tab 2: history
with tab_history:
    st.header("История на препоръките")
    log = tracker.read_log()
    if log.empty:
        st.info("Още няма записани препоръки. Те се записват автоматично при всяко сканиране.")
    else:
        played = log[log["won"].notna()] if "won" in log.columns else log.iloc[0:0]
        st.caption(f"{len(log)} препоръки, от тях изиграни {len(played)}. "
                   "Натисни **Попълни резултатите в историята**, за да се добавят новите резултати.")
        c1, c2, c3, c4 = st.columns(4)
        if len(played):
            c1.metric("Спечелени", f"{played['won'].mean():.0%}",
                      f"{100 * (played['won'].mean() - played['ours'].mean()):+.1f} т. спрямо очакваното",
                      help="Колко често препоръчаните отбори са печелили спрямо нашата оценка")
            c2.metric("Очаквано (наша оценка)", f"{played['ours'].mean():.0%}")
            clv = played["clv"].dropna()
            c3.metric("CLV", f"{clv.mean():+.1%}" if len(clv) else "—",
                      help="Нашият коефициент спрямо затварящия. Над 0 средно = пазарът се движи към нас. "
                           "Най-сигурният ранен знак за предимство (след ~50 препоръки).")
            bets = played[played["best_odds"] >= played["need"]].sort_values("Date", kind="stable")
            profit = tracker.profit(bets["best_odds"].to_numpy(dtype=float), bets["won"].to_numpy())
            c4.metric("Печалба (залози със стойност)", f"{profit.sum():+.2f} ед.",
                      f"{len(bets)} залога", delta_color="off",
                      help="По 1 единица на всяка препоръка със стойност, при най-добрия коефициент")

            if len(bets) >= 2:
                curve = bets.assign(cum=np.cumsum(profit), n=range(1, len(bets) + 1))
                st.subheader("Печалба във времето (1 единица на залог)")
                base = alt.Chart(curve).encode(
                    x=alt.X("n:Q", title="Залог №", axis=alt.Axis(tickMinStep=1, grid=False)),
                    y=alt.Y("cum:Q", title="Печалба (единици)"))
                line = base.mark_line(color=SERIES_COLOR, strokeWidth=2, point=alt.OverlayMarkDef(size=64, color=SERIES_COLOR))
                hover = base.mark_point(size=400, opacity=0).encode(tooltip=[
                    alt.Tooltip("Date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("Team:N", title="Отбор"),
                    alt.Tooltip("best_odds:Q", title="Коефициент", format=".2f"),
                    alt.Tooltip("cum:Q", title="Печалба общо", format="+.2f")])
                zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#9c9c9c", strokeDash=[4, 4]).encode(y="y:Q")
                st.altair_chart(zero + line + hover, width="stretch")
        else:
            c1.metric("Спечелени", "—")
            st.info("Още няма изиграни препоръки.")

        st.subheader("Всички препоръки")
        table = pd.DataFrame({
            "Дата": log["Date"].dt.strftime("%d.%m.%Y"),
            "Лига": log["League"].map(LEAGUE_NAMES),
            "Залог (победа)": log["Team"],
            "Мач": log["HomeTeam"] + " – " + log["AwayTeam"],
            "Наша оценка": log["ours"] * 100,
            "Трябва": log["need"],
            "Най-добър": log["best_odds"],
            "Стойност": np.where(log["best_odds"] >= log["need"], "✓", "—"),
            "Резултат": log["won"].map({1.0: "✓ победа", 0.0: "✗"}).fillna("предстои") if "won" in log else "предстои",
            "CLV": log["clv"] * 100 if "clv" in log else np.nan,
            "Правило": log["rule"].map(rule_bg),
        }).iloc[::-1]
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "Наша оценка": st.column_config.NumberColumn(format="%.0f%%"),
            "Трябва": st.column_config.NumberColumn(format="%.2f"),
            "Най-добър": st.column_config.NumberColumn(format="%.2f"),
            "CLV": st.column_config.NumberColumn(format="%+.1f%%"),
        })

# ---------------------------------------------------------------- tab 3: rules
with tab_rules:
    st.header("Правила (ситуации)")
    st.caption("Всяко правило е избрано само на старите сезони (обучение) и проверено на текущия (тест). "
               "„Разлика“ = колко по-често отборът печели, отколкото казва пазарът.")
    if st.button("Провери правилата отново"):
        with st.spinner("Проверявам правилата…"):
            st.session_state["log"] = run(situations.main)
    if not situations.REPORT_FILE.exists():
        st.info("Още няма отчет. Натисни **Провери правилата отново**.")
    else:
        rep = pd.read_csv(situations.REPORT_FILE)
        rep = rep[rep["n"] > 0]
        for part, title in [("train", "Обучение (стари сезони)"), ("test", "Тест (текущ сезон – не е ползван за избора)")]:
            r = rep[rep["part"] == part]
            if r.empty:
                continue
            st.subheader(title)
            st.dataframe(pd.DataFrame({
                "Правило": r["rule"].map(rule_bg),
                "Минава": np.where(r["passed"], "✓", "—"),
                "Мачове": r["n"].astype(int),
                "Спечелени": r["won"] * 100,
                "Пазар": r["mkt"] * 100,
                "Разлика (т.)": (r["won"] - r["mkt"]) * 100,
                "Доходност bet365": r["roi_b365"] * 100,
                "Доходност най-добър": r["roi_max"] * 100,
            }), hide_index=True, width="stretch", column_config={
                "Спечелени": st.column_config.NumberColumn(format="%.1f%%"),
                "Пазар": st.column_config.NumberColumn(format="%.1f%%"),
                "Разлика (т.)": st.column_config.NumberColumn(format="%+.1f"),
                "Доходност bet365": st.column_config.NumberColumn(format="%+.1f%%"),
                "Доходност най-добър": st.column_config.NumberColumn(format="%+.1f%%"),
            })
        st.caption(f"Отчет от {file_time(situations.REPORT_FILE)}.")
