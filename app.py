"""
app.py - Edge_Finder in the browser (Streamlit).

Run:   python -m streamlit run app.py
It opens http://localhost:8501 in your browser. Stop it with Ctrl+C in the terminal.

Pages (tabs):
  Мачове  - one card per recommended match: verdict, chances, odds needed, form of both teams, why it is listed
  История - how the picks turned out (won vs expected, CLV, profit)
  Как работи - plain explanation + the rules and how they did
One button "Обнови" runs everything: new results -> features -> scan (5 Odds API credits) -> fill in history.
"""
import contextlib
import html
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
from situations import RULE_NAMES_BG
import tracker
from config import MATCHES_FILE, MIN_EDGE
from odds_api import CREDITS_FILE, get_key
from team_names_bg import bg

LEAGUES = {"E0": ("🏴", "Англия · Висша лига"), "SP1": ("🇪🇸", "Испания · Ла Лига"),
           "D1": ("🇩🇪", "Германия · Бундеслига"), "I1": ("🇮🇹", "Италия · Серия А"),
           "F1": ("🇫🇷", "Франция · Лига 1")}
WEEKDAYS = ["понеделник", "вторник", "сряда", "четвъртък", "петък", "събота", "неделя"]
MONTHS = ["януари", "февруари", "март", "април", "май", "юни", "юли", "август", "септември", "октомври",
          "ноември", "декември"]
NEAR = 0.03          # "close to value": best odds at most this much below the odds needed

# Colours: one data series (slot 1 of the chart palette) + fixed status colours, always shown with icon + text
BLUE, GREY = "#257de0", "#9c9c9c"
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"

st.set_page_config(page_title="Edge_Finder", page_icon="⚽", layout="wide")

# Cards are plain HTML. Colours use transparency + "inherit", so they work in light AND dark mode.
st.markdown(f"""
<style>
.card {{border:1px solid rgba(128,128,128,.28); border-radius:14px; padding:16px 18px; margin-bottom:16px;}}
.card.good {{border-left:6px solid {GOOD};}} .card.warn {{border-left:6px solid {WARN};}}
.card.none {{border-left:6px solid rgba(128,128,128,.45);}}
.top {{display:flex; justify-content:space-between; font-size:.85rem; opacity:.75;}}
.teams {{font-size:1.25rem; font-weight:700; margin:6px 0 2px;}}
.teams .pick {{text-decoration:underline; text-decoration-color:{BLUE}; text-decoration-thickness:3px;
               text-underline-offset:4px;}}
.badge {{display:inline-block; padding:3px 10px; border-radius:999px; font-weight:600; font-size:.85rem;}}
.badge.good {{background:rgba(10,172,35,.16);}} .badge.warn {{background:rgba(251,179,21,.22);}}
.badge.none {{background:rgba(128,128,128,.16);}}
.row {{display:flex; gap:28px; flex-wrap:wrap; margin-top:12px;}}
.k {{font-size:.78rem; opacity:.7;}} .v {{font-size:1.15rem; font-weight:700;}}
.bar {{height:8px; border-radius:4px; background:rgba(128,128,128,.18); margin:3px 0 8px; width:220px;}}
.bar > div {{height:8px; border-radius:4px;}}
.form {{display:inline-flex; gap:4px; vertical-align:middle;}}
.dot {{width:22px; height:22px; border-radius:6px; font-size:.72rem; font-weight:700; color:#fff;
       display:inline-flex; align-items:center; justify-content:center; position:relative; cursor:pointer;
       outline:none;}}
/* click (or hover) on a result square -> a small bubble with the opponent and the score */
.dot .tip {{display:none; position:absolute; bottom:28px; left:50%; transform:translateX(-50%); z-index:10;
            white-space:nowrap; padding:5px 9px; border-radius:8px; font-weight:600; font-size:.8rem;
            background:#262730; color:#fafafa; box-shadow:0 2px 8px rgba(0,0,0,.25);}}
.dot:focus .tip, .dot:hover .tip {{display:block;}}
.dot:focus {{box-shadow:0 0 0 2px {BLUE};}}
.why {{margin-top:10px; font-size:.92rem;}}
details.more {{margin-top:12px; border-top:1px solid rgba(128,128,128,.25); padding-top:8px;}}
details.more summary {{cursor:pointer; font-weight:600; font-size:.92rem; list-style:none;}}
details.more summary::-webkit-details-marker {{display:none;}}
details.more summary::before {{content:"▸ "; display:inline-block; width:1em;}}
details.more[open] summary::before {{content:"▾ ";}}
table.stats {{border-collapse:collapse; width:100%; margin-top:8px; font-size:.88rem;}}
table.stats th, table.stats td {{padding:5px 8px; text-align:right; border-bottom:1px solid rgba(128,128,128,.18);}}
table.stats th:first-child, table.stats td:first-child {{text-align:left; opacity:.8;}}
table.stats th {{font-weight:700;}}
.note {{font-size:.78rem; opacity:.7; margin-top:6px;}}
/* Streamlit's own top bar (menu ⋮, Deploy, "Running...") is English and cannot be translated: hide it.
   Refresh with F5 instead of the menu's "Rerun". */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], #MainMenu {{display:none !important;}}
.block-container {{padding-top:2rem;}}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def run(func):
    """Runs a script's main() and returns what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            func()
        except SystemExit as stop:
            print(stop)
    return out.getvalue()


def show_html(text):
    """Shows an HTML block. Leading spaces are removed: in Markdown, 4+ spaces would turn a line into code."""
    st.markdown("\n".join(line.strip() for line in text.splitlines()), unsafe_allow_html=True)


def bg_date(d, weekday=False):
    """2026-12-02 -> "2 декември" or, with weekday=True, "сряда, 2 декември"."""
    text = f"{d.day} {MONTHS[d.month - 1]}"
    return f"{WEEKDAYS[d.weekday()]}, {text}" if weekday else text


def result_text(r):
    """History row -> "✓ победа · Барселона 2:1 Атлетико Мадрид", "✗ загуба · …" or "⏳ предстои"."""
    if "won" not in r or pd.isna(r["won"]):
        return "⏳ предстои"
    word = "✓ победа" if r["won"] == 1 else "✗ загуба"
    if pd.notna(r.get("home_goals")):
        if r["home_goals"] == r["away_goals"]:
            word = "✗ равен"      # the bet (team to win) is lost on a draw too
        return f"{word} · {bg(r['HomeTeam'])} {int(r['home_goals'])}:{int(r['away_goals'])} {bg(r['AwayTeam'])}"
    return word


def file_time(path):
    if not path.exists():
        return "никога"
    t = datetime.fromtimestamp(path.stat().st_mtime)
    return f"{bg_date(t)}, {t:%H:%M}"


@st.cache_data
def load_matches(stamp):
    """Played matches (stamp = file time, so the cache refreshes when the file changes)."""
    return pd.read_csv(MATCHES_FILE, parse_dates=["Date"], low_memory=False,
                       usecols=["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS",
                                "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"])


def last_games(m, team, before, n=5):
    """The team's last n games before a date: list of (letter, match text), oldest first.
    The match text is written like the real match, home team first: "Arsenal 2:1 Chelsea"."""
    g = m[((m["HomeTeam"] == team) | (m["AwayTeam"] == team)) & (m["Date"] < before)].tail(n)
    out = []
    for r in g.itertuples():
        home = r.HomeTeam == team
        gf, ga = (r.FTHG, r.FTAG) if home else (r.FTAG, r.FTHG)
        letter = "П" if gf > ga else "Р" if gf == ga else "З"   # победа / равен / загуба
        out.append((letter, f"{bg(r.HomeTeam)} {int(r.FTHG)}:{int(r.FTAG)} {bg(r.AwayTeam)}"))
    return out


STAT_GAMES = 10   # match statistics use each team's last 10 games


def team_numbers(g, team):
    """Per-game averages over the games in g, seen from `team`'s side (for = this team, against = opponent)."""
    home = g["HomeTeam"] == team
    mine = lambda h, a: np.where(home, g[h], g[a]).mean()
    theirs = lambda h, a: np.where(home, g[a], g[h]).mean()
    return {
        "gf": mine("FTHG", "FTAG"), "ga": theirs("FTHG", "FTAG"),
        "over": ((g["FTHG"] + g["FTAG"]) > 2.5).mean(), "btts": ((g["FTHG"] > 0) & (g["FTAG"] > 0)).mean(),
        "sf": mine("HS", "AS"), "sa": theirs("HS", "AS"),
        "cf": mine("HC", "AC"), "ca": theirs("HC", "AC"),
        "yel": mine("HY", "AY"), "fouls": mine("HF", "AF"),
    }


def poisson_at_most(k, lam):
    """Chance of at most k goals when lam goals are expected (Poisson distribution)."""
    return sum(np.exp(-lam) * lam ** i / np.prod(range(1, i + 1)) for i in range(k + 1))


def stats_html(m, r):
    """Fold-out block: both teams' recent numbers, and what they add up to in THIS match.
    'In this match' = this team's attack against the other team's defence, averaged
    (e.g. home goals = (home scored + away conceded) / 2)."""
    h, a = (team_numbers(m[((m["HomeTeam"] == t) | (m["AwayTeam"] == t)) & (m["Date"] < r["Date"])]
                         .tail(STAT_GAMES), t) for t in (r["HomeTeam"], r["AwayTeam"]))
    home_goals, away_goals = (h["gf"] + a["ga"]) / 2, (a["gf"] + h["ga"]) / 2
    exp = lambda f, ag: (h[f] + a[ag]) / 2 + (a[f] + h[ag]) / 2        # both attacks vs both defences
    rows = [
        ("Голове (вкарани / допуснати)", f"{h['gf']:.1f} / {h['ga']:.1f}", f"{a['gf']:.1f} / {a['ga']:.1f}",
         f"<b>{home_goals + away_goals:.1f}</b> общо ({home_goals:.1f} – {away_goals:.1f})"),
        ("Над 2.5 гола", f"{h['over']:.0%} от мачовете", f"{a['over']:.0%} от мачовете",
         f"<b>{1 - poisson_at_most(2, home_goals + away_goals):.0%}</b> шанс"),
        ("И двата отбелязват", f"{h['btts']:.0%} от мачовете", f"{a['btts']:.0%} от мачовете",
         f"<b>{(1 - np.exp(-home_goals)) * (1 - np.exp(-away_goals)):.0%}</b> шанс"),
        ("Удари (за / срещу)", f"{h['sf']:.1f} / {h['sa']:.1f}", f"{a['sf']:.1f} / {a['sa']:.1f}",
         f"<b>{exp('sf', 'sa'):.0f}</b> общо"),
        ("Корнери (за / срещу)", f"{h['cf']:.1f} / {h['ca']:.1f}", f"{a['cf']:.1f} / {a['ca']:.1f}",
         f"<b>{exp('cf', 'ca'):.1f}</b> общо"),
        ("Жълти картони", f"{h['yel']:.1f}", f"{a['yel']:.1f}", f"<b>{h['yel'] + a['yel']:.1f}</b> общо"),
        ("Направени фалове", f"{h['fouls']:.1f}", f"{a['fouls']:.1f}", f"<b>{h['fouls'] + a['fouls']:.0f}</b> общо"),
    ]
    head = "".join(f"<th>{html.escape(x)}</th>" for x in
                   ["", bg(r["HomeTeam"]), bg(r["AwayTeam"]), "В този мач (очаквано)"])
    body = "".join(f"<tr><td>{k}</td><td>{x}</td><td>{y}</td><td>{z}</td></tr>" for k, x, y, z in rows)
    return (f'<details class="more"><summary>📊 Статистика за мача: голове, двата отбелязват, корнери, '
            f'картони, фалове</summary><table class="stats"><tr>{head}</tr>{body}</table>'
            f'<div class="note">Отборите: средно на мач в последните им {STAT_GAMES} мача. „В този мач“: '
            f'атаката на единия срещу защитата на другия (напр. голове на домакина = (негови вкарани + '
            f'допуснати от госта) / 2); шансовете са по разпределението на Поасон. Само за информация, не е '
            f'препоръка за залог: за над/под 2.5 проверката на 5 сезона не намери предимство пред '
            f'букмейкърите, а за останалите няма коефициенти, с които да се провери.</div></details>')


def form_html(games):
    """Coloured squares П/Р/З. tabindex makes a square clickable: clicking it shows the match in a bubble."""
    colour = {"П": GOOD, "Р": GREY, "З": BAD}
    dots = "".join(f'<span class="dot" tabindex="0" style="background:{colour[l]}">{l}'
                   f'<span class="tip">{html.escape(text)}</span></span>' for l, text in games)
    return f'<span class="form">{dots}</span>'


def verdict(best, need):
    if pd.notna(best) and best >= need:
        return "good", "✓ Има стойност"
    if pd.notna(best) and best >= need - NEAR:
        return "warn", "≈ Близо"
    return "none", "— Няма стойност"


def why_text(r):
    """Why this match is listed, in plain words."""
    parts = [f"пазарът го смята за силен фаворит ({r['mkt']:.0%})"]
    if r["win_streak"] >= 3:
        parts.append(f"има {int(r['win_streak'])} поредни победи")
    if pd.notna(r.get("form5_ppg")) and r["form5_ppg"] >= 2.4:
        parts.append(f"в отлична форма ({r['form5_ppg']:.1f} точки на мач в последните 5)")
    if pd.notna(r.get("shot_bal")) and r["shot_bal"] >= 6:
        parts.append(f"доминира по удари (+{r['shot_bal']:.0f} на мач)")
    extra = r["p_est"] - r["mkt"]
    return (f"<b>{html.escape(bg(r['Team']))}</b> " + ", ".join(parts) +
            f". В минали сезони такива отбори печелят по-често, отколкото казват коефициентите – "
            f"затова нашата оценка е с {extra * 100:.0f} т. по-висока.")


def card(r, m):
    kind, label = verdict(r["odds_max"], r["min_odds"])
    flag, league = LEAGUES.get(r["League"], ("", r["League"]))
    day = bg_date(r["Date"], weekday=True)
    time = f" · {r['Time']}" if isinstance(r.get("Time"), str) and r["Time"] else ""
    home, away = r["HomeTeam"], r["AwayTeam"]
    name = lambda t: f'<span class="pick">{html.escape(bg(t))}</span>' if t == r["Team"] else html.escape(bg(t))
    best = f"{r['odds_max']:.2f}" if pd.notna(r["odds_max"]) else "—"
    where = html.escape(r["best_book"]) if isinstance(r.get("best_book"), str) and r["best_book"] else ""
    show_html(f"""
<div class="card {kind}">
  <div class="top"><span>{flag} {league}</span><span>{day}{time}</span></div>
  <div class="teams">{name(home)} <span style="opacity:.5">–</span> {name(away)}</div>
  <span class="badge {kind}">{label}</span>
  <span style="margin-left:8px; font-size:.9rem">Залог: <b>победа на {html.escape(bg(r['Team']))}</b></span>
  <div class="row">
    <div><div class="k">Шанс по пазара</div><div class="v">{r['mkt']:.0%}</div>
         <div class="bar"><div style="width:{r['mkt'] * 100:.0f}%; background:{GREY}"></div></div>
         <div class="k">Нашата оценка</div><div class="v">{r['p_est']:.0%}</div>
         <div class="bar"><div style="width:{r['p_est'] * 100:.0f}%; background:{BLUE}"></div></div></div>
    <div><div class="k">Трябва коефициент поне</div><div class="v">{r['min_odds']:.2f}</div>
         <div class="k" style="margin-top:10px">Най-добър сега</div><div class="v">{best}</div>
         <div class="k">{where}</div></div>
    <div><div class="k">Форма (последни 5, най-новият вдясно) – натисни за резултата</div>
         <div style="margin:4px 0">{form_html(last_games(m, home, r['Date']))} &nbsp;{html.escape(bg(home))}</div>
         <div>{form_html(last_games(m, away, r['Date']))} &nbsp;{html.escape(bg(away))}</div></div>
  </div>
  <div class="why">{why_text(r)}</div>
  {stats_html(m, r)}
</div>""")


# ---------------------------------------------------------------- header + the one button
left, right = st.columns([3, 2])
with left:
    st.title("⚽ Edge_Finder")
    st.caption("Търси фаворити, които печелят по-често, отколкото казват коефициентите. "
               "Само препоръки – никога не залага сам.")
with right:
    credits = CREDITS_FILE.read_text(encoding="utf-8").strip() if CREDITS_FILE.exists() else "?"
    st.write("")
    if st.button("🔄 Обнови", type="primary", width="stretch",
                 help="Нови резултати → сканиране на предстоящите мачове → история. Използва 5 кредита."):
        with st.status("Обновявам…", expanded=True) as box:
            st.write("Свалям резултатите…")
            log = run(download_data.main) + run(features.main)
            st.write("Сканирам предстоящите мачове…")
            log += run(scanner.main)
            st.write("Попълвам историята…")
            log += run(tracker.main)
            box.update(label="Готово", state="complete", expanded=False)
        st.session_state["log"] = log
        st.cache_data.clear()
    source = f"The Odds API · остават {credits} кредита" if get_key() else "football-data (няма ключ за The Odds API)"
    st.caption(f"Последно сканиране: {file_time(scanner.PICKS_FILE)} · {source}")

tab_matches, tab_history, tab_how = st.tabs(["Мачове", "История", "Как работи"])

# ---------------------------------------------------------------- page 1: match cards
with tab_matches:
    if not scanner.PICKS_FILE.exists():
        st.info("Още няма сканиране. Натисни **🔄 Обнови** горе вдясно.")
    else:
        picks = pd.read_csv(scanner.PICKS_FILE, parse_dates=["Date"])
        picks = picks[picks["Date"] >= pd.Timestamp.today().normalize()].copy()
        if picks.empty:
            st.info("Мачовете от последното сканиране вече са изиграни. Натисни **🔄 Обнови**.")
        else:
            picks["kind"] = [verdict(b, n)[0] for b, n in zip(picks["odds_max"], picks["min_odds"])]
            n_good, n_warn = int((picks["kind"] == "good").sum()), int((picks["kind"] == "warn").sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("✓ Със стойност", n_good)
            c2.metric("≈ Близо", n_warn, help=f"Най-добрият коефициент е до {NEAR:.2f} под нужния – "
                                              "провери, може твоят букмейкър да дава малко повече")
            c3.metric("Фаворити в списъка", len(picks))

            f1, f2 = st.columns([2, 3])
            show = f1.segmented_control("Покажи", ["Със стойност", "Със стойност и близо", "Всички"],
                                        default="Със стойност и близо")
            leagues = f2.pills("Лиги", list(LEAGUES), selection_mode="multi", default=list(LEAGUES),
                               format_func=lambda c: f"{LEAGUES[c][0]} {LEAGUES[c][1]}")
            keep = {"Със стойност": ["good"], "Със стойност и близо": ["good", "warn"]}.get(show, ["good", "warn", "none"])
            view = picks[picks["kind"].isin(keep) & picks["League"].isin(leagues or [])]
            order = {"good": 0, "warn": 1, "none": 2}
            view = view.assign(o=view["kind"].map(order)).sort_values(["o", "Date"])

            if view.empty:
                st.info("Няма мачове за този избор. Пробвай „Всички“.")
            m = load_matches(MATCHES_FILE.stat().st_mtime)
            cols = st.columns(2)
            for i, (_, r) in enumerate(view.iterrows()):
                with cols[i % 2]:
                    card(r, m)
            st.caption("Провери коефициента у своя букмейкър: ако е поне колкото „Трябва коефициент поне“, "
                       "залогът има стойност по нашата оценка. Коефициентите се менят до мача.")

# ---------------------------------------------------------------- page 2: history
with tab_history:
    log = tracker.read_log()
    played = log[log["won"].notna()] if "won" in log.columns else log.iloc[0:0]
    if log.empty:
        st.info("Още няма записани препоръки. Записват се сами при всяко обновяване.")
    else:
        st.caption(f"{len(log)} препоръки досега, от тях изиграни {len(played)}. "
                   "Резултатите се попълват при **🔄 Обнови** (football-data ги качва ден-два след мача).")
        c1, c2, c3, c4 = st.columns(4)
        if len(played):
            bets = played[played["best_odds"] >= played["need"]].sort_values("Date", kind="stable")
            profit = tracker.profit(bets["best_odds"].to_numpy(dtype=float), bets["won"].to_numpy())
            clv = played["clv"].dropna()
            c1.metric("Спечелени", f"{played['won'].mean():.0%}",
                      f"{100 * (played['won'].mean() - played['ours'].mean()):+.0f} т. спрямо очакваното")
            c2.metric("Очаквахме", f"{played['ours'].mean():.0%}")
            c3.metric("Спрямо затварянето (CLV)", f"{clv.mean():+.1%}" if len(clv) else "—",
                      help="Нашият коефициент спрямо затварящия. Над 0 средно = пазарът се движи към нас. "
                           "Най-сигурният ранен знак за предимство (след ~50 препоръки).")
            c4.metric("Печалба", f"{profit.sum():+.2f} ед.", f"{len(bets)} залога със стойност", delta_color="off")
            if len(bets) >= 2:
                curve = bets.assign(cum=np.cumsum(profit), n=range(1, len(bets) + 1), TeamBG=bets["Team"].map(bg))
                base = alt.Chart(curve).encode(
                    x=alt.X("n:Q", title="Залог №", axis=alt.Axis(tickMinStep=1, grid=False)),
                    y=alt.Y("cum:Q", title="Печалба (единици)"))
                line = base.mark_line(color=BLUE, strokeWidth=2, point=alt.OverlayMarkDef(size=64, color=BLUE))
                hover = base.mark_point(size=400, opacity=0).encode(tooltip=[
                    alt.Tooltip("Date:T", title="Дата", format="%d.%m.%Y"), alt.Tooltip("TeamBG:N", title="Отбор"),
                    alt.Tooltip("best_odds:Q", title="Коефициент", format=".2f"),
                    alt.Tooltip("cum:Q", title="Печалба общо", format="+.2f")])
                zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(y="y:Q")
                st.markdown("**Печалба във времето** (1 единица на залог)")
                st.altair_chart(zero + line + hover, width="stretch")
        else:
            st.info("Още няма изиграни препоръки.")

        result = [result_text(r) for _, r in log.iterrows()]
        st.dataframe(pd.DataFrame({
            "Дата": log["Date"].map(bg_date),
            "Лига": log["League"].map(lambda c: " ".join(LEAGUES.get(c, ("", c)))),
            "Залог": log["Team"].map(bg),
            "Мач": log["HomeTeam"].map(bg) + " – " + log["AwayTeam"].map(bg),
            "Резултат": result,
            "Трябваше": log["need"],
            "Най-добър": log["best_odds"],
            "Стойност": np.where(log["best_odds"] >= log["need"], "✓", "—"),
            "Спрямо затварянето": log["clv"] * 100 if "clv" in log else np.nan,
        }).iloc[::-1], hide_index=True, width="stretch", column_config={
            "Трябваше": st.column_config.NumberColumn(format="%.2f"),
            "Най-добър": st.column_config.NumberColumn(format="%.2f"),
            "Спрямо затварянето": st.column_config.NumberColumn(
                format="%+.1f%%", help="Нашият коефициент спрямо този точно преди мача (CLV). Над 0 = пазарът се е движил към нас."),
        })

# ---------------------------------------------------------------- page 3: how it works
with tab_how:
    st.markdown(f"""
**Идеята.** Силните фаворити печелят малко по-често, отколкото казват коефициентите – особено когато са
в серия от победи. Edge_Finder търси такива мачове и смята **най-ниския коефициент**, при който залогът
още е изгоден (поне {MIN_EDGE:.0%} предимство по нашата оценка).

**Как да го ползваш.**
1. Натисни **🔄 Обнови** (2–3 пъти седмично, например вторник и петък).
2. В **Мачове** виж картите с ✓ или ≈.
3. Отвори своя букмейкър: ако коефициентът за победа е поне колкото „Трябва коефициент поне“ – има стойност.
4. След мачовете **История** показва как се справят препоръките.

**Важно.** Предимството е малко (няколко процента), а залозите са на ниски коефициенти – една изненада
изяжда няколко печалби. Резултатът личи чак след десетки залози. Най-ранният честен знак е **CLV** в Историята.
""")
    st.subheader("Правилата и как са се справили")
    if st.button("Провери правилата отново"):
        with st.spinner("Проверявам…"):
            st.session_state["log"] = run(situations.main)
    if situations.REPORT_FILE.exists():
        rep = pd.read_csv(situations.REPORT_FILE)
        rep = rep[rep["n"] > 0]
        st.dataframe(pd.DataFrame({
            "Правило": rep["rule"].map(lambda r: RULE_NAMES_BG.get(r, r)),
            "Част": rep["part"].map({"train": "стари сезони", "test": "текущ сезон"}),
            "Минава": np.where(rep["passed"], "✓", "—"),
            "Мачове": rep["n"].astype(int),
            "Спечелени": rep["won"] * 100,
            "Пазарът казва": rep["mkt"] * 100,
            "Разлика (т.)": (rep["won"] - rep["mkt"]) * 100,
        }), hide_index=True, width="stretch", column_config={
            "Спечелени": st.column_config.NumberColumn(format="%.1f%%"),
            "Пазарът казва": st.column_config.NumberColumn(format="%.1f%%"),
            "Разлика (т.)": st.column_config.NumberColumn(format="%+.1f"),
        })
    if st.session_state.get("log"):
        with st.expander("Технически подробности от последното обновяване"):
            st.code(st.session_state["log"], language=None)
