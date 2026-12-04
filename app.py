"""
app.py - Edge_Finder in the browser (Streamlit).

Run:   python -m streamlit run app.py
It opens http://localhost:8501 in your browser. Stop it with Ctrl+C in the terminal.

Pages (tabs):
  Мачове  - one card per recommended match: the best bet (by edge) at the top, then a fold-out list of
            ALL markets of the match (odds, market chance, our estimate, edge, expected numbers)
  История - how the picks turned out (won vs expected, CLV, profit)
  Как работи - plain explanation + the rules and how they did
One button "Обнови" runs everything: new results -> features -> scan (10 Odds API credits + 3 per picked match for BTTS/corners/cards) -> fill in history.

Edge is shown ONLY for markets where our estimate was tested on past seasons (the team-to-win rules).
Other markets show their odds and expected numbers, marked "непроверено" / "няма коефициенти".
Colours/theme: .streamlit/config.toml (dark) + the CSS below.
"""
import base64
import contextlib
import html
import json
import io
from datetime import datetime

import altair as alt
from PIL import Image
import requests
import numpy as np
import pandas as pd
import streamlit as st

import calibration
import download_data
import features
import scanner
import situations
from situations import RULE_NAMES_BG
import tracker
from team_logos import logo_path
from config import DATA_DIR, MATCHES_FILE, MIN_EDGE
from odds_api import CREDITS_FILE, get_key
from team_names_bg import bg

# league code -> (name, API-Football league id for the logo)
LEAGUES = {"E0": ("Premier League", 39), "SP1": ("La Liga", 140), "D1": ("Bundesliga", 78),
           "I1": ("Serie A", 135), "F1": ("Ligue 1", 61)}
LOGO_URL = "https://media.api-sports.io/football/leagues/{id}.png"
LOGO_DIR = DATA_DIR / "logos"     # downloaded once, then read from disk
WEEKDAYS = ["понеделник", "вторник", "сряда", "четвъртък", "петък", "събота", "неделя"]
MONTHS = ["януари", "февруари", "март", "април", "май", "юни", "юли", "август", "септември", "октомври",
          "ноември", "декември"]
BIG_EDGE = 0.10      # a market with at least this edge gets its own eye-catching strip on the card
STAT_GAMES = 10      # match statistics use each team's last 10 games

# Colours: one data series + fixed status colours (always shown with an icon + text, never colour alone)
BLUE, GREY = "#3b82f6", "#8b93a7"
GOOD, WARN, BAD = "#22c55e", "#fbb315", "#ef4444"

st.set_page_config(page_title="Edge_Finder", page_icon="⚽", layout="wide")

# All cards are plain HTML styled here. Fixed dark theme (see .streamlit/config.toml).
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
:root {{--bg:#0b0f19; --panel:#121827; --panel2:#182033; --line:#232c42; --text:#e6e9f0; --muted:#8b93a7;
        --blue:{BLUE}; --good:{GOOD}; --warn:{WARN}; --bad:{BAD};}}
html, body, .stApp, .stMarkdown, .stMarkdown *, button p, input, label {{font-family:'Inter', system-ui, sans-serif;}}
.block-container {{padding-top:1.4rem; max-width:1180px;}}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stStatusWidget"],
[data-testid="stDecoration"], #MainMenu {{display:none !important;}}
.num {{font-variant-numeric:tabular-nums;}}

/* page background: a soft blue / violet glow at the top */
[data-testid="stAppViewContainer"] {{background:transparent;}}
.stApp {{background:radial-gradient(1100px 420px at 15% -8%, rgba(59,130,246,.16), transparent 60%),
                    radial-gradient(900px 380px at 95% -10%, rgba(139,92,246,.14), transparent 60%), var(--bg) !important;}}

/* hero header: one glass panel with the brand, live info chips and the refresh button */
.st-key-hero {{background:linear-gradient(135deg, rgba(24,32,51,.92), rgba(18,24,39,.92));
               border:1px solid rgba(99,130,255,.22); border-radius:20px; padding:22px 26px 18px;
               box-shadow:0 20px 50px -24px rgba(59,130,246,.45), inset 0 1px 0 rgba(255,255,255,.05);
               position:relative; overflow:hidden;}}
.st-key-hero::before {{content:""; position:absolute; inset:0 0 auto 0; height:2px;
                       background:linear-gradient(90deg,#3b82f6,#8b5cf6,#22c55e);}}
.brand {{display:flex; align-items:center; gap:16px;}}
.mark {{width:54px; height:54px; border-radius:16px; flex:none; display:flex; align-items:center; justify-content:center;
        background:linear-gradient(135deg,#3b82f6 0%,#8b5cf6 100%); box-shadow:0 10px 28px -8px rgba(99,102,241,.7);}}
.brand h1 {{font-size:1.9rem; font-weight:800; margin:0; padding:0; letter-spacing:-.03em; line-height:1.1;
            background:linear-gradient(90deg,#ffffff 0%,#c7d2fe 60%,#a5b4fc 100%);
            -webkit-background-clip:text; background-clip:text; color:transparent;}}
.brand h1 span {{background:linear-gradient(90deg,#60a5fa,#a78bfa); -webkit-background-clip:text;
                 background-clip:text; color:transparent;}}
.brand p {{margin:4px 0 0; color:var(--muted); font-size:.86rem;}}
.chips {{display:flex; flex-wrap:wrap; gap:8px; margin-top:16px;}}
.chip {{display:inline-flex; align-items:center; gap:8px; padding:6px 12px; border-radius:999px; font-size:.78rem;
        font-weight:500; color:#c3c9d6; background:rgba(255,255,255,.04); border:1px solid var(--line);}}
.chip b {{color:var(--text); font-weight:600;}}
.live {{width:8px; height:8px; border-radius:50%; background:var(--good); box-shadow:0 0 0 0 rgba(34,197,94,.6);
        animation:pulse 2s infinite;}}
@keyframes pulse {{0% {{box-shadow:0 0 0 0 rgba(34,197,94,.55);}} 70% {{box-shadow:0 0 0 8px rgba(34,197,94,0);}}
                   100% {{box-shadow:0 0 0 0 rgba(34,197,94,0);}}}}
.meter {{width:54px; height:5px; border-radius:3px; background:var(--line); overflow:hidden;}}
.meter > div {{height:5px; border-radius:3px;}}

/* the refresh button */
.st-key-refresh button {{background:linear-gradient(135deg,#3b82f6,#8b5cf6) !important; border:none !important;
                         min-height:50px; border-radius:14px !important; font-weight:600; letter-spacing:.01em;
                         box-shadow:0 12px 28px -10px rgba(99,102,241,.8); transition:transform .15s, box-shadow .15s;}}
.st-key-refresh button:hover {{transform:translateY(-1px); box-shadow:0 16px 34px -10px rgba(99,102,241,.95);}}
.st-key-refresh button p {{font-size:.95rem; color:#fff !important;}}
.refresh-note {{color:var(--muted); font-size:.74rem; text-align:center; margin-top:6px;}}

/* tabs as a pill switcher */
[data-testid="stTabs"] [role="tablist"] {{gap:4px; background:var(--panel); border:1px solid var(--line) !important;
                                          border-radius:12px; padding:4px; width:fit-content; margin:10px 0 6px;
                                          box-shadow:none !important;}}
[data-testid="stTab"] {{padding:8px 20px !important; border-radius:9px; transition:background .15s;}}
[data-testid="stTab"] p {{font-weight:600; font-size:.88rem; color:var(--muted);}}
[data-testid="stTab"]:hover p {{color:var(--text);}}
[data-testid="stTab"][aria-selected="true"] {{background:linear-gradient(135deg,#3b82f6,#6366f1);
                                             box-shadow:0 6px 18px -8px rgba(99,102,241,.9);}}
[data-testid="stTab"][aria-selected="true"] p {{color:#fff;}}
[data-testid="stTabs"] .react-aria-SelectionIndicator {{display:none;}}

/* KPI tiles */
.kpis {{display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:8px 0 14px;}}
.kpi {{background:linear-gradient(180deg, rgba(255,255,255,.03), transparent), var(--panel);
        border:1px solid var(--line); border-radius:14px; padding:16px 18px; position:relative; overflow:hidden;}}
.kpi::before {{content:""; position:absolute; left:0; top:0; right:0; height:3px; background:var(--accent, var(--blue));}}
.kpi::after {{content:""; position:absolute; right:-30px; top:-30px; width:110px; height:110px; border-radius:50%;
              background:var(--accent, var(--blue)); opacity:.07;}}
.kpi:nth-child(1) {{--accent:var(--good);}} .kpi:nth-child(2) {{--accent:var(--warn);}}
.kpi:nth-child(3) {{--accent:#f97316;}} .kpi:nth-child(4) {{--accent:#8b5cf6;}}
.kpi .l {{color:var(--muted); font-size:.78rem; font-weight:500; text-transform:uppercase; letter-spacing:.04em;}}
.kpi .n {{font-size:2rem; font-weight:800; margin-top:4px; letter-spacing:-.02em;}}
.kpi .s {{color:var(--muted); font-size:.78rem;}}

/* match card */
.mc {{background:var(--panel); border:1px solid var(--line); border-radius:14px; margin-bottom:16px; overflow:hidden;}}
.mc-head {{display:flex; justify-content:space-between; align-items:center; padding:10px 18px;
           border-bottom:1px solid var(--line); color:var(--muted); font-size:.82rem; font-weight:500;}}
.pill {{display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
        font-size:.78rem; font-weight:600; color:var(--text);}}
.pill::before {{content:""; width:7px; height:7px; border-radius:50%;}}
.pill.good {{background:rgba(34,197,94,.14);}} .pill.good::before {{background:var(--good);}}
.pill.warn {{background:rgba(251,179,21,.14);}} .pill.warn::before {{background:var(--warn);}}
.pill.none {{background:rgba(139,147,167,.14);}} .pill.none::before {{background:var(--muted);}}
.mc-body {{display:grid; grid-template-columns:1.25fr 1fr; gap:0;}}
.fixture {{padding:16px 18px; display:grid; grid-template-columns:1fr auto 1fr; align-items:center; gap:10px;}}
.team {{text-align:center;}}
.team .tl {{width:52px; height:52px; object-fit:contain; background:#fff; border-radius:50%; padding:7px;
            margin-bottom:8px; box-shadow:0 0 0 1px var(--line);}}
.team .nm {{font-weight:600; font-size:1.05rem; margin-bottom:8px;}}
.team .nm.pick {{color:#93c5fd;}}
.ko {{text-align:center; color:var(--muted); font-size:.78rem;}}
.ko b {{display:block; color:var(--text); font-size:1.25rem; font-weight:700;}}

/* best bet panel */
.best {{border-left:1px solid var(--line); padding:14px 18px; background:var(--panel2);}}
.best .lbl {{color:var(--muted); font-size:.72rem; font-weight:600; text-transform:uppercase; letter-spacing:.05em;}}
.best .bet {{font-size:1.05rem; font-weight:600; margin:4px 0 10px; display:flex; align-items:center; gap:8px;
            flex-wrap:wrap;}}
.best .grid {{display:grid; grid-template-columns:repeat(3,1fr); gap:8px;}}
.best .k {{color:var(--muted); font-size:.72rem;}}
.best .v {{font-size:1.2rem; font-weight:700;}}
.best .v.good {{color:var(--good);}} .best .v.warn {{color:var(--warn);}} .best .v.bad {{color:var(--bad);}}
.best .bk {{color:var(--muted); font-size:.72rem; margin-top:8px;}}
.bars {{margin-top:10px;}}
.bars .r {{display:grid; grid-template-columns:96px 1fr 46px; align-items:center; gap:8px; font-size:.75rem;
          color:var(--muted); margin:3px 0;}}
.bars .t {{height:6px; border-radius:3px; background:var(--line);}}
.bars .t > div {{height:6px; border-radius:3px;}}
.bars .p {{text-align:right; color:var(--text); font-weight:600;}}

/* form squares: click (or hover) one -> bubble with the opponent and the score */
.form {{display:inline-flex; gap:4px;}}
.dot {{width:20px; height:20px; border-radius:5px; font-size:.66rem; font-weight:700; color:#fff;
       display:inline-flex; align-items:center; justify-content:center; position:relative; cursor:pointer; outline:none;}}
.fi {{display:inline-flex; flex-direction:column; align-items:center; gap:4px; position:relative; cursor:pointer;
       outline:none; border-radius:6px; padding:2px;}}
.fi .fl {{width:18px; height:18px; object-fit:contain; background:#fff; border-radius:50%; padding:1px;}}
.fi:focus {{box-shadow:0 0 0 2px var(--blue);}}
.fi .tip {{display:none; position:absolute; bottom:48px; left:50%; transform:translateX(-50%); z-index:10;
            white-space:nowrap; width:max-content; align-items:center; gap:6px;
            padding:5px 9px; border-radius:7px; font-weight:600; font-size:.76rem;
            background:#e6e9f0; color:#0b0f19; box-shadow:0 4px 14px rgba(0,0,0,.4);}}
.fi:focus .tip, .fi:hover .tip {{display:flex;}}
.tip .tlg {{width:18px; height:18px; object-fit:contain; background:#fff; border-radius:50%;}}

.big {{display:flex; flex-wrap:wrap; align-items:center; gap:6px 14px; padding:10px 18px; font-size:.86rem;
        border-top:1px solid var(--line); background:linear-gradient(90deg,rgba(251,179,21,.16),rgba(251,179,21,.03));
        border-left:3px solid var(--warn);}}
.big .bl {{font-size:.72rem; font-weight:700; text-transform:uppercase; letter-spacing:.05em; color:#fcd34d;}}
.best .mn {{display:inline-flex; align-items:center; gap:6px;}}
.best .ml {{width:24px; height:24px; object-fit:contain; background:#fff; border-radius:50%; padding:2px;}}
.big .mn {{display:inline-flex; align-items:center; gap:6px; color:var(--text);}}
.big .ml {{width:22px; height:22px; object-fit:contain; background:#fff; border-radius:50%; padding:2px;}}
.big .be {{font-weight:700; color:#fcd34d; font-size:1rem;}}
.big span {{color:#c3c9d6;}}
.league {{display:inline-flex; align-items:center; gap:8px; color:var(--text); font-weight:600;}}
.league .lg {{width:24px; height:24px; object-fit:contain; background:#fff; border-radius:6px; padding:2px;}}
.st-key-leagues button p {{display:flex; align-items:center; gap:7px;}}
.st-key-leagues button p::before {{content:""; width:18px; height:18px; border-radius:4px; background:#fff center/14px
                                   no-repeat;}}
.why {{padding:12px 18px; border-top:1px solid var(--line); color:#c3c9d6; font-size:.86rem; line-height:1.5;}}

/* fold-outs */
details.fold {{border-top:1px solid var(--line);}}
details.fold summary {{cursor:pointer; list-style:none; padding:11px 18px; font-weight:600; font-size:.86rem;
                       display:flex; justify-content:space-between; align-items:center;}}
details.fold summary:hover {{background:var(--panel2);}}
details.fold summary::-webkit-details-marker {{display:none;}}
details.fold summary::after {{content:"›"; color:var(--muted); font-size:1.2rem; transition:transform .15s;}}
details.fold[open] summary::after {{transform:rotate(90deg);}}
details.fold summary .c {{color:var(--muted); font-weight:500; margin-left:auto; margin-right:12px; font-size:.78rem;}}
.tbl {{width:100%; border-collapse:collapse; font-size:.84rem;}}
.tbl th {{color:var(--muted); font-weight:500; font-size:.72rem; text-transform:uppercase; letter-spacing:.04em;
          text-align:right; padding:8px 12px; border-bottom:1px solid var(--line); background:var(--panel2);}}
.tbl td {{text-align:right; padding:9px 12px; border-bottom:1px solid var(--line); font-variant-numeric:tabular-nums;}}
.tbl th:first-child, .tbl td:first-child {{text-align:left; padding-left:18px;}}
.tbl .mn {{display:inline-flex; align-items:center; gap:6px;}}
.tbl th .mn {{text-transform:none; letter-spacing:0; color:var(--text); font-weight:600; font-size:.8rem;}}
.tbl .ml {{width:20px; height:20px; object-fit:contain; background:#fff; border-radius:50%; padding:2px;}}
.tbl tr:last-child td {{border-bottom:none;}}
.tbl tr.top td {{background:rgba(59,130,246,.08);}}
.tbl td.good {{color:var(--good); font-weight:600;}} .tbl td.warn {{color:var(--warn); font-weight:600;}}
.tbl td.bad {{color:var(--bad); font-weight:600;}}
.tbl .sub {{display:block; color:var(--muted); font-size:.72rem;}}
.tag {{display:inline-block; padding:2px 8px; border-radius:6px; font-size:.7rem; font-weight:600;
       background:var(--line); color:var(--muted);}}
.tag.ok {{background:rgba(34,197,94,.14); color:#86efac;}}
.tag.no {{background:rgba(239,68,68,.12); color:#fca5a5;}}
.tbl td.muted {{color:var(--muted);}}
.tbl td.off {{color:var(--muted); opacity:.6;}}
.tbl .grp td {{background:transparent; color:var(--muted); font-size:.7rem; font-weight:600; text-transform:uppercase;
               letter-spacing:.05em; padding-top:12px;}}
.note {{color:var(--muted); font-size:.74rem; padding:8px 18px 14px; line-height:1.5;}}

@media (max-width: 760px) {{
  .mc-body {{grid-template-columns:1fr;}} .best {{border-left:none; border-top:1px solid var(--line);}}
  .kpis {{grid-template-columns:1fr;}} .tbl th:nth-child(4), .tbl td:nth-child(4) {{display:none;}}
}}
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


def num(x, fmt):
    """Formats a number, or "—" when it is missing."""
    return "—" if x is None or pd.isna(x) else format(x, fmt)


@st.cache_data
def load_matches(stamp):
    """Played matches (stamp = file time, so the cache refreshes when the file changes)."""
    return pd.read_csv(MATCHES_FILE, parse_dates=["Date"], low_memory=False,
                       usecols=["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HS", "AS",
                                "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"])


def load_fixtures():
    """Upcoming matches with all their odds from the last scan: {(home, away): row}."""
    if not scanner.FIXTURES_FILE.exists():
        return {}
    fx = pd.read_csv(scanner.FIXTURES_FILE)
    return {(r["HomeTeam"], r["AwayTeam"]): r for _, r in fx.iterrows()}


def load_extras():
    """BTTS / corners / cards odds from the last scan: {(home, away): row}."""
    if not scanner.EXTRAS_FILE.exists():
        return {}
    ex = pd.read_csv(scanner.EXTRAS_FILE)
    return {(r["HomeTeam"], r["AwayTeam"]): r for _, r in ex.iterrows()}


@st.cache_data
@st.cache_data
def logo_uri(path, size=96):
    """Logo file -> small PNG as a data: URI (embedded in the page; small, so the page stays fast). None if missing."""
    if not path.exists():
        return None
    img = Image.open(path).convert("RGBA")
    img.thumbnail((size, size))
    out = io.BytesIO()
    img.save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def league_logo_uri(code):
    """League logo (downloaded once to data/logos/) as a data: URI, or None."""
    path = LOGO_DIR / f"{code}.png"
    if not path.exists() and code in LEAGUES:
        try:
            response = requests.get(LOGO_URL.format(id=LEAGUES[code][1]), timeout=15)
            response.raise_for_status()
            LOGO_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
        except Exception:
            return None
    return logo_uri(path)


def league_logo(code):
    uri = league_logo_uri(code)
    return f'<img class="lg" src="{uri}" alt="">' if uri else ""


@st.cache_data
def team_logo(team):
    """Club logo as an embedded <img>, or "" if not downloaded yet (python team_logos.py)."""
    uri = logo_uri(logo_path(team))
    return f'<img class="tl" src="{uri}" alt="">' if uri else ""


def league_html(code):
    name = LEAGUES[code][0] if code in LEAGUES else code
    return f'<span class="league">{league_logo(code) if code in LEAGUES else ""}{html.escape(name)}</span>'


def last_games(m, team, before, n=5):
    """The team's last n games before a date, oldest first: list of (letter, home, away, home goals, away goals,
    opponent). Written like the real match, home team first."""
    g = m[((m["HomeTeam"] == team) | (m["AwayTeam"] == team)) & (m["Date"] < before)].tail(n)
    out = []
    for r in g.itertuples():
        home = r.HomeTeam == team
        gf, ga = (r.FTHG, r.FTAG) if home else (r.FTAG, r.FTHG)
        letter = "П" if gf > ga else "Р" if gf == ga else "З"   # победа / равен / загуба
        out.append((letter, r.HomeTeam, r.AwayTeam, int(r.FTHG), int(r.FTAG), r.AwayTeam if home else r.HomeTeam))
    return out


def form_html(games):
    """Opponent's logo above a coloured square П/Р/З. tabindex makes it clickable: clicking (or hovering)
    shows the match with both logos and the score in a bubble."""
    colour = {"П": GOOD, "Р": "#4b5568", "З": BAD}
    small = lambda t, cls: team_logo(t).replace('class="tl"', f'class="{cls}"')
    items = ""
    for letter, home, away, hg, ag, opp in games:
        tip = (f'<span class="tip">{small(home, "tlg")}<span>{html.escape(bg(home))}</span><b>{hg}:{ag}</b>'
               f'<span>{html.escape(bg(away))}</span>{small(away, "tlg")}</span>')
        items += (f'<span class="fi" tabindex="0">{small(opp, "fl")}'
                  f'<span class="dot" style="background:{colour[letter]}">{letter}</span>{tip}</span>')
    return f'<span class="form">{items}</span>'


# ---------------------------------------------------------------- numbers for one match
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
        "yel": mine("HY", "AY"), "cards": mine("HY", "AY") + mine("HR", "AR"), "fouls": mine("HF", "AF"),
    }


def poisson_at_most(k, lam):
    """Chance of at most k goals when lam goals are expected (Poisson distribution)."""
    return sum(np.exp(-lam) * lam ** i / np.prod(range(1, i + 1)) for i in range(k + 1))


def expectations(m, r):
    """What both teams' last 10 games add up to in THIS match.
    Goals/shots/corners: this team's attack against the other team's defence, averaged
    (home goals = (home scored + away conceded) / 2). Over 2.5 / BTTS chance by Poisson."""
    h, a = (team_numbers(m[((m["HomeTeam"] == t) | (m["AwayTeam"] == t)) & (m["Date"] < r["Date"])]
                         .tail(STAT_GAMES), t) for t in (r["HomeTeam"], r["AwayTeam"]))
    hg, ag = (h["gf"] + a["ga"]) / 2, (a["gf"] + h["ga"]) / 2
    both = lambda f, ag_: (h[f] + a[ag_]) / 2 + (a[f] + h[ag_]) / 2
    return dict(h=h, a=a, hg=hg, ag=ag, goals=hg + ag, over=1 - poisson_at_most(2, hg + ag),
                btts=(1 - np.exp(-hg)) * (1 - np.exp(-ag)), shots=both("sf", "sa"), corners=both("cf", "ca"),
                yellows=h["yel"] + a["yel"], cards=h["cards"] + a["cards"], fouls=h["fouls"] + a["fouls"])


def load_calibration():
    """Tested curves from calibration.py (market chance -> real chance) and their test results."""
    if not calibration.CALIBRATION_FILE.exists():
        return {}
    return json.loads(calibration.CALIBRATION_FILE.read_text(encoding="utf-8"))


CAL = load_calibration()


def tested_row(group, name, key, odds, book, mkt):
    """A market with our TESTED estimate (calibration.py): chance, edge and how the test went."""
    c = CAL.get(key)
    if c is None or pd.isna(mkt):
        return dict(group=group, name=name, odds=odds, book=book, mkt=mkt, ours=np.nan, edge=np.nan,
                    status="nomodel")
    ours = float(calibration.apply(c["a"], c["b"], mkt))
    t = c["test"]
    return dict(group=group, name=name, odds=odds, book=book, mkt=mkt, ours=ours,
                edge=ours * odds - 1 if pd.notna(odds) else np.nan,
                status="tested" if c["passed"] else "failed",
                test=f"Тест на 4 сезона: {t['n']} залога с edge ≥ {MIN_EDGE:.0%}, доходност {t['roi']:+.1%} "
                     f"(±{t['se']:.1%})")


def fair(odds):
    """Average odds of all outcomes of one market -> chances without the bookmaker's margin."""
    inv = np.array([1 / o if pd.notna(o) and o > 0 else np.nan for o in odds])
    return inv / inv.sum() if not np.isnan(inv).any() else [np.nan] * len(odds)


def total_rows(group, label, prefix, x, lam):
    """Over / under rows of a corners or cards line. Our chance: Poisson around the expected total (UNTESTED).
    Whole lines (e.g. 10.0): exactly 10 = stake back, so edge = win x odds + push - 1."""
    point = x.get(f"{prefix}_line", np.nan) if x is not None else np.nan
    if pd.isna(point):
        return []
    k = int(np.floor(point))
    push = 0.0
    if point == k:   # whole line
        push = poisson_at_most(k, lam) - poisson_at_most(k - 1, lam)
    under = poisson_at_most(k if point != k else k - 1, lam)
    over = 1 - under - push
    p = fair([x[f"{prefix}_avg_over"], x[f"{prefix}_avg_under"]])
    out = []
    for side, name, ours, mkt in (("over", "над", over, p[0]), ("under", "под", under, p[1])):
        odds = x[f"{prefix}_max_{side}"]
        out.append(dict(group=group, name=f"{label} {name} {point:g}", odds=odds,
                        book=x[f"{prefix}_book_{side}"] if isinstance(x[f"{prefix}_book_{side}"], str) else "",
                        mkt=mkt, ours=ours, edge=ours * odds + push - 1 if pd.notna(odds) else np.nan,
                        status="untested", code=f"{prefix}_{side}", line=point))
    return out


def market_rows(r, f, e, x=None):
    """All markets of the match. Each row: group, name, odds, book, mkt, ours, edge, status.
    edge (= ours x odds - 1, expected return per unit) is filled ONLY when 'ours' was tested on past seasons."""
    home, away, team = r["HomeTeam"], r["AwayTeam"], r["Team"]
    g = (lambda c: f.get(c, np.nan)) if f is not None else (lambda c: np.nan)
    book = lambda c: g(c) if isinstance(g(c), str) else ""
    rows = []

    p1x2 = fair([g("AvgH"), g("AvgD"), g("AvgA")])
    for side, name, p in (("H", f"Победа {bg(home)}", p1x2[0]), ("D", "Равен", p1x2[1]),
                          ("A", f"Победа {bg(away)}", p1x2[2])):
        picked = side in "HA" and (home if side == "H" else away) == team
        if picked:   # the rule's bet: tested estimate -> real edge
            odds = r["odds_max"]
            rows.append(dict(group="Краен изход", name=name, odds=odds, book=r.get("best_book", ""),
                             mkt=r["mkt"], ours=r["p_est"], edge=r["p_est"] * odds - 1 if pd.notna(odds) else np.nan,
                             status="tested", need=r["min_odds"], code=side))
        else:
            key = {"H": "home", "D": "draw", "A": "away"}[side]
            rows.append(tested_row("Краен изход", name, key, g(f"Max{side}"), book(f"MaxBook{side}"), p) | {"code": side})
        # logos in the markets table: the winning team, or both teams for a draw
        rows[-1]["logos"] = {"H": [home], "D": [home, away], "A": [away]}[side]

    pou = fair([g("Avg>2.5"), g("Avg<2.5")])
    rows.append(tested_row("Голове", "Над 2.5 гола", "over25", g("Max>2.5"), book("MaxBook>2.5"), pou[0])
                | {"code": "goals_over", "line": 2.5})
    rows.append(tested_row("Голове", "Под 2.5 гола", "under25", g("Max<2.5"), book("MaxBook<2.5"), pou[1])
                | {"code": "goals_under", "line": 2.5})
    if x is not None and pd.notna(x.get("btts_max_yes", np.nan)):
        pb = fair([x["btts_avg_yes"], x["btts_avg_no"]])
        for side, name, ours, mkt in (("yes", "И двата отбелязват – да", e["btts"], pb[0]),
                                      ("no", "И двата отбелязват – не", 1 - e["btts"], pb[1])):
            odds = x[f"btts_max_{side}"]
            rows.append(dict(group="Голове", name=name, odds=odds, mkt=mkt, ours=ours,
                             book=x[f"btts_book_{side}"] if isinstance(x[f"btts_book_{side}"], str) else "",
                             edge=ours * odds - 1 if pd.notna(odds) else np.nan, status="untested",
                             code=f"btts_{side}"))
    else:
        rows.append(dict(group="Голове", name="И двата отбора отбелязват", odds=np.nan, book="",
                         mkt=np.nan, ours=e["btts"], edge=np.nan, status="noodds"))
    rows += total_rows("Корнери и картони", "Корнери", "corners", x, e["corners"])
    rows += total_rows("Корнери и картони", "Картони", "cards", x, e["cards"])
    return rows


STATUS = {"tested": ('<span class="tag ok">✓ доказано</span>', "Предимството е проверено на минали сезони"),
          "nomodel": ('<span class="tag">без модел</span>', "Нямаме собствена оценка – само пазарът"),
          "untested": ('<span class="tag">≈ груба оценка</span>',
                       "Коефициентите са от днес. Нашата оценка е проста сметка от последните 10 мача (Поасон) – "
                       "дава ориентир, но не е доказано, че бие букмейкъра"),
          "failed": ('<span class="tag no">✗ без предимство</span>',
                     "Оценката е проверена, но залозите с edge не са печелили в миналото – не залагай по нея"),
          "noodds": ('<span class="tag">няма коеф.</span>', "Букмейкърите още не дават коефициенти за този мач")}


def edge_class(edge):
    return "good" if edge >= MIN_EDGE else "warn" if edge >= 0 else "bad"


def markets_html(rows):
    """Fold-out table with every market of the match."""
    head = ("<tr><th>Пазар</th><th>Коеф.</th><th title='1 ÷ коефициента: шансът, при който залогът е на нула'>"
            "Нужен шанс</th><th>Пазарът</th><th>Наша оценка</th><th>Edge</th><th></th></tr>")
    body, group = "", None
    for x in rows:
        if x["group"] != group:
            group = x["group"]
            body += f'<tr class="grp"><td colspan="7">{group}</td></tr>'
        tag, tip = STATUS[x["status"]]
        tip = x.get("test", tip)
        odds = num(x["odds"], ".2f") + (f'<span class="sub">{html.escape(x["book"])}</span>' if x["book"] else "")
        ours = num(x["ours"], ".1%")
        if pd.notna(x["edge"]) and x["status"] == "failed":   # tested, but never made money: no colour
            edge = f'<td class="off">{x["edge"]:+.1%}</td>'
        elif pd.notna(x["edge"]) and x["status"] == "untested":   # not proven: grey, never green
            edge = f'<td class="muted">≈ {x["edge"]:+.1%}</td>'
        elif pd.notna(x["edge"]):
            edge = f'<td class="{edge_class(x["edge"])}">{x["edge"]:+.1%}</td>'
        else:
            edge = "<td>—</td>"
        cls = ' class="top"' if x.get("mark") else ""
        logos = "".join(team_logo(t).replace('class="tl"', 'class="ml"') for t in x.get("logos", []))
        body += (f'<tr{cls} title="{html.escape(tip)}"><td><span class="mn">{logos}{html.escape(x["name"])}</span></td><td>{odds}</td>'
                 f'<td>{num(1 / x["odds"] if pd.notna(x["odds"]) else np.nan, ".1%")}</td>'
                 f'<td>{num(x["mkt"], ".0%")}</td><td>{ours}</td>{edge}<td>{tag}</td></tr>')
    n_odds = sum(pd.notna(x["odds"]) for x in rows)
    return (f'<details class="fold"><summary>Всички пазари<span class="c">{len(rows)} пазара · '
            f'{n_odds} с коефициенти</span></summary><table class="tbl">{head}{body}</table>'
            f'<div class="note">Коеф. = най-добрият при нормален букмейкър. <b>Нужен шанс</b> = 1 ÷ коеф.: колко често '
            f'трябва да печели залогът, за да е на нула. Пазарът = шанс по средните коефициенти '
            f'без марж (затова е по-нисък от нужния шанс – в коефициента има марж). <b>Edge е положителен само когато '
            f'нашата оценка е над нужния шанс</b>, не над пазара. Наша оценка за 1X2 и над/под 2.5 = как такива шансове са се сбъдвали в минали сезони '
            f'(calibration.py). Edge = наша оценка × коеф. − 1.<br>'
            f'<b>✓ доказано</b> – предимството е проверено на минали сезони. '
            f'<b>✗ без предимство</b> – проверено: залозите с такъв edge не са печелили, затова е блед. '
            f'<b>≈ груба оценка</b> (BTTS, корнери, картони) – edge има, но е от проста сметка по последните '
            f'{STAT_GAMES} мача; не знае съдията и съставите, затова е в сиво. Разлика с пазара над 10 т. '
            f'обикновено значи грешка в сметката, не в букмейкъра. Задръж мишката върху реда за подробности.'
            f'</div></details>')


def teams_html(e, r):
    """Fold-out table: both teams' recent per-game numbers."""
    h, a = e["h"], e["a"]
    rows = [("Голове вкарани / допуснати", f"{h['gf']:.1f} / {h['ga']:.1f}", f"{a['gf']:.1f} / {a['ga']:.1f}",
             f"{e['goals']:.1f} ({e['hg']:.1f} – {e['ag']:.1f})"),
            ("Над 2.5 гола", f"{h['over']:.0%}", f"{a['over']:.0%}", f"{e['over']:.0%}"),
            ("И двата отбелязват", f"{h['btts']:.0%}", f"{a['btts']:.0%}", f"{e['btts']:.0%}"),
            ("Удари за / срещу", f"{h['sf']:.1f} / {h['sa']:.1f}", f"{a['sf']:.1f} / {a['sa']:.1f}",
             f"{e['shots']:.0f}"),
            ("Корнери за / срещу", f"{h['cf']:.1f} / {h['ca']:.1f}", f"{a['cf']:.1f} / {a['ca']:.1f}",
             f"{e['corners']:.1f}"),
            ("Картони (жълти + червени)", f"{h['cards']:.1f}", f"{a['cards']:.1f}", f"{e['cards']:.1f}"),
            ("Направени фалове", f"{h['fouls']:.1f}", f"{a['fouls']:.1f}", f"{e['fouls']:.0f}")]
    th = lambda t: (f'<th><span class="mn">{team_logo(t).replace('class="tl"', 'class="ml"')}'
                    f'{html.escape(bg(t))}</span></th>')
    head = (f"<tr><th>Средно на мач</th>{th(r['HomeTeam'])}{th(r['AwayTeam'])}<th>В този мач</th></tr>")
    body = "".join(f"<tr><td>{k}</td><td>{x}</td><td>{y}</td><td><b>{z}</b></td></tr>" for k, x, y, z in rows)
    return (f'<details class="fold"><summary>Статистика<span class="c">последни {STAT_GAMES} мача на двата отбора'
            f'</span></summary><table class="tbl">{head}{body}</table>'
            f'<div class="note">„В този мач“ = очаквано: атаката на единия срещу защитата на другия, '
            f'шансовете по Поасон. Проценти при отборите = в колко от мачовете им се е случило.</div></details>')


def with_need(x):
    """Adds the lowest odds that still give MIN_EDGE (ours x odds - 1 >= MIN_EDGE), if missing."""
    x = dict(x)
    x.setdefault("need", (1 + MIN_EDGE) / x["ours"])
    return x


def best_bet(rows):
    """The MOST LIKELY market that still has a positive edge. If no market has a positive edge:
    the one with the highest edge (the card then says "Няма стойност")."""
    with_edge = [x for x in rows if pd.notna(x["edge"])]
    if not with_edge:
        return None
    positive = [x for x in with_edge if x["edge"] > 0]
    if positive:
        return with_need(max(positive, key=lambda x: x["ours"]))
    return with_need(max(with_edge, key=lambda x: x["edge"]))


def biggest_edge(rows, best):
    """The market with the biggest edge, if it is at least BIG_EDGE and not already the best bet."""
    with_edge = [x for x in rows if pd.notna(x["edge"])]
    if not with_edge:
        return None
    top = max(with_edge, key=lambda x: x["edge"])
    return top if top["edge"] >= BIG_EDGE and (best is None or top["name"] != best["name"]) else None


def big_html(x, home, away):
    """Eye-catching strip: the market with a huge edge. Logos: the team of a win bet, else both teams."""
    tag, _ = STATUS[x["status"]]
    logos = "".join(team_logo(t).replace('class="tl"', 'class="ml"') for t in x.get("logos") or [home, away])
    book = f' · {html.escape(x["book"])}' if x["book"] else ""
    return (f'<div class="big"><span class="bl">🔥 Най-голям edge</span><span class="mn">{logos}<b>{html.escape(x["name"])}</b></span>'
            f'<span class="be">{x["edge"]:+.1%}</span><span>коеф. {num(x["odds"], ".2f")}{book}</span>'
            f'<span>шанс {x["ours"]:.0%}</span>{tag}</div>')


def verdict(best):
    """Card colour from the best bet's edge."""
    edge = best["edge"] if best else np.nan
    if pd.notna(edge) and edge >= MIN_EDGE:
        return "good", "Има стойност"
    if pd.notna(edge) and edge >= 0:
        return "warn", "Близо до стойност"
    return "none", "Няма стойност"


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


def best_html(x, home, away):
    """The panel with the best bet: the market with the highest edge, with its label (доказано / груба оценка...)."""
    edge = x["edge"]
    edge_txt = f'<div class="v {edge_class(edge)}">{edge:+.1%}</div>' if pd.notna(edge) else '<div class="v">—</div>'
    tag, tip = STATUS[x["status"]]
    logos = "".join(team_logo(t).replace('class="tl"', 'class="ml"') for t in x.get("logos") or [home, away])
    bars = "".join(f'<div class="r"><span>{lbl}</span><div class="t"><div style="width:{p * 100:.0f}%;'
                   f'background:{c}"></div></div><span class="p">{p:.1%}</span></div>'
                   for lbl, p, c in (("Пазарът", x["mkt"], GREY), ("Нужен шанс", 1 / x["odds"], "#e6e9f0"),
                                     ("Наша оценка", x["ours"], BLUE)))
    book = f'<div class="bk">Най-добър коефициент: {html.escape(x["book"])}</div>' if x["book"] else ""
    return f"""
<div class="best">
  <div class="lbl">Най-добър залог · най-вероятен с положителен edge</div>
  <div class="bet"><span class="mn">{logos}{html.escape(x['name'])}</span> <span title="{html.escape(x.get('test', tip))}">{tag}</span></div>
  <div class="grid">
    <div><div class="k">Edge</div>{edge_txt}</div>
    <div><div class="k">Коеф. сега</div><div class="v num">{num(x['odds'], '.2f')}</div></div>
    <div><div class="k">Нужен поне</div><div class="v num">{x['need']:.2f}</div></div>
  </div>
  <div class="bars">{bars}</div>
  {book}
</div>"""


def match_markets(r, m, fixtures, extras):
    """All markets of a match + the best one by edge."""
    e = expectations(m, r)
    rows = market_rows(r, fixtures.get((r["HomeTeam"], r["AwayTeam"])), e, extras.get((r["HomeTeam"], r["AwayTeam"])))
    best = best_bet(rows)
    for x in rows:   # highlight the best bet's row in the table
        x["mark"] = best is not None and x["name"] == best["name"]
    return e, rows, best


def card(r, m, e, rows, best):
    kind, label = verdict(best)
    time = r["Time"] if isinstance(r.get("Time"), str) and r["Time"] else "—"
    home, away = r["HomeTeam"], r["AwayTeam"]

    def team(t):
        cls = "nm pick" if best and best["name"] == f"Победа {bg(t)}" else "nm"
        return (f'<div class="team">{team_logo(t)}<div class="{cls}">{html.escape(bg(t))}</div>'
                f'{form_html(last_games(m, t, r["Date"]))}</div>')

    big = biggest_edge(rows, best)
    show_html(f"""
<div class="mc">
  <div class="mc-head">{league_html(r["League"])}<span class="pill {kind}">{label}</span></div>
  <div class="mc-body">
    <div class="fixture">{team(home)}<div class="ko"><b>{time}</b>{bg_date(r['Date'], weekday=True)}</div>{team(away)}</div>
    {best_html(best, home, away) if best else '<div class="best"><div class="lbl">Няма коефициенти</div></div>'}
  </div>
  {big_html(big, home, away) if big else ""}
  <div class="why">{why_text(r)}</div>
  {markets_html(rows)}
  {teams_html(e, r)}
</div>""")


def log_best_bets(picks, info):
    """Saves each match's best bet (only with a positive edge) to the history; the first one seen is kept."""
    rows = []
    for i, r in picks.iterrows():
        b = info[i][2]
        if b is None or not (b["edge"] > 0) or "code" not in b:
            continue
        rows.append(dict(Date=r["Date"], HomeTeam=r["HomeTeam"], AwayTeam=r["AwayTeam"], League=r["League"],
                         market=b["name"], code=b["code"], line=b.get("line", np.nan), odds=b["odds"],
                         book=b["book"], ours=round(b["ours"], 4), mkt=round(b["mkt"], 4), edge=round(b["edge"], 4),
                         status=b["status"]))
    tracker.log_best(pd.DataFrame(rows))


def best_result_text(r):
    """Best-bet history row -> "✓ спечелен · Интер 2:1 Торино", "✗ загубен · …", "↺ върнат залог" or "⏳ предстои"."""
    if pd.isna(r.get("result")):
        return "⏳ предстои"
    word = {1.0: "✓ спечелен", 0.0: "✗ загубен", 0.5: "↺ върнат залог"}[r["result"]]
    return f"{word} · {bg(r['HomeTeam'])} {int(r['home_goals'])}:{int(r['away_goals'])} {bg(r['AwayTeam'])}"


STATUS_WORD = {"tested": "✓ доказано", "failed": "✗ без предимство", "untested": "≈ груба оценка"}


def best_history():
    """History page part 1: how the app's best bets (any market) turned out."""
    best = tracker.read_best()
    if best.empty:
        st.info("Още няма записани най-добри залози. Записват се сами, когато отвориш „Мачове“.")
        return
    for c in ["result", "profit", "home_goals", "away_goals"]:   # empty until the first match is played
        best[c] = pd.to_numeric(best[c], errors="coerce") if c in best.columns else np.nan
    done = best[best["result"].notna()]
    wins = done["result"].map({1.0: 1.0, 0.0: 0.0, 0.5: np.nan}).dropna()
    show_html(kpis_html([
        ("Записани", len(best), f"изиграни {len(done)}"),
        ("Спечелени", f"{wins.mean():.0%}" if len(wins) else "—", "без върнатите залози"),
        ("Очаквахме", f"{done['ours'].mean():.0%}" if len(done) else "—", "средно по нашата оценка"),
        ("Печалба", f"{done['profit'].sum():+.2f} ед." if len(done) else "—",
         f"доходност {done['profit'].mean():+.1%}" if len(done) else "1 единица на залог")]))

    if len(done):   # how each kind of estimate is doing - the point of logging them
        g = done.groupby("status").agg(bets=("profit", "size"), won=("result", lambda x: (x == 1).mean()),
                                       ours=("ours", "mean"), profit=("profit", "sum"), roi=("profit", "mean"))
        st.markdown("**По вид оценка** – тук ще личи дали „грубата оценка“ наистина печели")
        st.dataframe(pd.DataFrame({
            "Оценка": g.index.map(lambda k: STATUS_WORD.get(k, k)), "Залози": g["bets"],
            "Спечелени": g["won"] * 100, "Очаквахме": g["ours"] * 100,
            "Печалба (ед.)": g["profit"], "Доходност": g["roi"] * 100}),
            hide_index=True, width="stretch", column_config={
                "Спечелени": st.column_config.NumberColumn(format="%.0f%%"),
                "Очаквахме": st.column_config.NumberColumn(format="%.0f%%"),
                "Печалба (ед.)": st.column_config.NumberColumn(format="%+.2f"),
                "Доходност": st.column_config.NumberColumn(format="%+.1f%%")})

    best = best.sort_values("Date", ascending=False)
    st.dataframe(pd.DataFrame({
        "Дата": best["Date"].map(bg_date),
        " ": best["League"].map(league_logo_uri),
        "  ": best["HomeTeam"].map(lambda t: logo_uri(logo_path(t))),
        "Мач": best["HomeTeam"].map(bg) + " – " + best["AwayTeam"].map(bg),
        "   ": best["AwayTeam"].map(lambda t: logo_uri(logo_path(t))),
        "Залог": best["market"],
        "Оценка": best["status"].map(lambda k: STATUS_WORD.get(k, k)),
        "Коеф.": best["odds"], "Edge": best["edge"] * 100, "Шанс": best["ours"] * 100,
        "Резултат": [best_result_text(r) for _, r in best.iterrows()],
        "Печалба": best["profit"],
    }), hide_index=True, width="stretch", column_config={
        " ": st.column_config.ImageColumn(width=40), "  ": st.column_config.ImageColumn(width=40),
        "   ": st.column_config.ImageColumn(width=40),
        "Коеф.": st.column_config.NumberColumn(format="%.2f"),
        "Edge": st.column_config.NumberColumn(format="%+.1f%%"),
        "Шанс": st.column_config.NumberColumn(format="%.0f%%"),
        "Печалба": st.column_config.NumberColumn(format="%+.2f", help="1 единица на залог при записания коефициент")})


def kpis_html(items):
    tiles = "".join(f'<div class="kpi"><div class="l">{l}</div><div class="n num">{n}</div><div class="s">{s}</div></div>'
                    for l, n, s in items)
    return f'<div class="kpis">{tiles}</div>'


# ---------------------------------------------------------------- header + the one button
MARK_SVG = ("<svg width='30' height='30' viewBox='0 0 24 24' fill='none' stroke='#fff' stroke-width='2.2' "
            "stroke-linecap='round' stroke-linejoin='round'><polyline points='3 17 9 11 13 15 21 7'/>"
            "<polyline points='15 7 21 7 21 13'/></svg>")   # a rising line: "finding the edge"


def ago(path):
    """How long ago a file was written: "преди 5 мин", "преди 3 ч", "вчера"... or "никога"."""
    if not path.exists():
        return "никога"
    minutes = (datetime.now() - datetime.fromtimestamp(path.stat().st_mtime)).total_seconds() / 60
    if minutes < 1:
        return "току-що"
    if minutes < 60:
        return f"преди {minutes:.0f} мин"
    if minutes < 24 * 60:
        return f"преди {minutes / 60:.0f} ч"
    return file_time(path)


def next_match_text():
    """The next upcoming match from the last scan: "днес 21:30", "утре 16:00" or "събота 16:30"."""
    if not scanner.PICKS_FILE.exists():
        return None
    p = pd.read_csv(scanner.PICKS_FILE, parse_dates=["Date"])
    p = p[p["Date"] >= pd.Timestamp.today().normalize()].sort_values(["Date", "Time"])
    if p.empty:
        return None
    d, t = p.iloc[0]["Date"], p.iloc[0]["Time"] if isinstance(p.iloc[0]["Time"], str) else ""
    days = (d.normalize() - pd.Timestamp.today().normalize()).days
    day = "днес" if days == 0 else "утре" if days == 1 else WEEKDAYS[d.weekday()]
    return f"{day} {t}".strip()


def hero_chips(credits):
    """Live info under the title: last scan, next match, credits left (with a small meter)."""
    chips = [f'<span class="chip"><span class="live"></span>Обновено <b>{ago(scanner.PICKS_FILE)}</b></span>']
    nxt = next_match_text()
    if nxt:
        chips.append(f'<span class="chip">⚽ Следващ мач <b>{nxt}</b></span>')
    if get_key():
        left = int(credits) if str(credits).isdigit() else None
        if left is not None:
            colour = GOOD if left >= 200 else WARN if left >= 80 else BAD
            chips.append(f'<span class="chip">⚡ <b>{left}</b> кредита<span class="meter"><div style="width:'
                         f'{min(left / 500, 1) * 100:.0f}%; background:{colour}"></div></span></span>')
    else:
        chips.append('<span class="chip">Източник <b>football-data</b></span>')
    return f'<div class="chips">{"".join(chips)}</div>'


credits = CREDITS_FILE.read_text(encoding="utf-8").strip() if CREDITS_FILE.exists() else "?"
with st.container(key="hero"):
    left, right = st.columns([3, 1.1], vertical_alignment="center")
with left:
    show_html(f"""<div class="brand"><div class="mark">{MARK_SVG}</div><div><h1>Edge <span>Finder</span></h1>
<p>Фаворити, които печелят по-често, отколкото казват коефициентите · само препоръки, никога не залага сам</p></div></div>
{hero_chips(credits)}""")
with right:
    if st.button("⟳  Обнови данните", type="primary", width="stretch", key="refresh",
                 help="Нови резултати → сканиране на предстоящите мачове → история. Използва 10 кредита + 3 на препоръчан мач (BTTS, корнери, картони)."):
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
    show_html('<div class="refresh-note">≈ 10 кредита + 3 на мач от списъка</div>')

tab_matches, tab_history, tab_how = st.tabs(["Мачове", "История", "Как работи"])

# ---------------------------------------------------------------- page 1: match cards
with tab_matches:
    if not scanner.PICKS_FILE.exists():
        st.info("Още няма сканиране. Натисни **Обнови данните** горе вдясно.")
    else:
        picks = pd.read_csv(scanner.PICKS_FILE, parse_dates=["Date"])
        picks = picks[picks["Date"] >= pd.Timestamp.today().normalize()].copy()
        if picks.empty:
            st.info("Мачовете от последното сканиране вече са изиграни. Натисни **Обнови данните**.")
        else:
            m = load_matches(MATCHES_FILE.stat().st_mtime)
            fixtures, extras = load_fixtures(), load_extras()
            # every match: all markets and the best bet by edge (from ANY market)
            info = {i: match_markets(r, m, fixtures, extras) for i, r in picks.iterrows()}
            picks["kind"] = [verdict(info[i][2])[0] for i in picks.index]
            picks["best_edge"] = [info[i][2]["edge"] if info[i][2] else -9 for i in picks.index]
            n_good, n_warn = int((picks["kind"] == "good").sum()), int((picks["kind"] == "warn").sum())
            log_best_bets(picks, info)
            n_big = sum(any(pd.notna(x["edge"]) and x["edge"] >= BIG_EDGE for x in info[i][1]) for i in picks.index)
            show_html(kpis_html([("Със стойност", n_good, f"най-добрият залог има edge поне {MIN_EDGE:.0%}"),
                                 ("Близо до стойност", n_warn, f"най-добрият залог има edge между 0 и {MIN_EDGE:.0%}"),
                                 ("🔥 Огромен edge", n_big, f"мачове с пазар с edge поне {BIG_EDGE:.0%}"),
                                 ("Мачове в списъка", len(picks), "силни фаворити по проверените правила")]))

            f1, f2 = st.columns([2, 3])
            show = f1.segmented_control("Покажи", ["Със стойност", "И близо", "Всички"], default="И близо")
            leagues = f2.pills("Лиги", list(LEAGUES), selection_mode="multi", default=list(LEAGUES),
                               format_func=lambda c: LEAGUES[c][0], key="leagues")
            # a league logo in front of each button (CSS: the n-th button gets the n-th league's logo)
            show_html("<style>" + "".join(
                f'.st-key-leagues button:nth-of-type({n}) p::before {{background-image:url("{league_logo_uri(c)}");}}'
                for n, c in enumerate(LEAGUES, start=1) if league_logo_uri(c)) + "</style>")
            keep = {"Със стойност": ["good"], "И близо": ["good", "warn"]}.get(show, ["good", "warn", "none"])
            view = picks[picks["kind"].isin(keep) & picks["League"].isin(leagues or [])]
            order = {"good": 0, "warn": 1, "none": 2}
            view = view.assign(o=view["kind"].map(order)).sort_values(["o", "best_edge"], ascending=[True, False])

            if view.empty:
                st.info("Няма мачове за този избор. Пробвай „Всички“.")
            for i, r in view.iterrows():
                card(r, m, *info[i])
            st.caption("Провери коефициента у своя букмейкър: ако е поне колкото „Нужен поне“, "
                       "залогът има стойност по нашата оценка. Коефициентите се менят до мача.")

# ---------------------------------------------------------------- page 2: history
with tab_history:
    part = st.segmented_control("Покажи", ["Най-добри залози", "Победи по правилата"], default="Най-добри залози",
                                key="history_part")
    if part != "Победи по правилата":
        best_history()
    else:
        log = tracker.read_log()
        played = log[log["won"].notna()] if "won" in log.columns else log.iloc[0:0]
        if log.empty:
            st.info("Още няма записани препоръки. Записват се сами при всяко обновяване.")
        else:
            st.caption(f"{len(log)} препоръки досега, от тях изиграни {len(played)}. "
                       "Резултатите се попълват при **Обнови данните** (football-data ги качва ден-два след мача).")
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
                " ": log["League"].map(league_logo_uri),
                "Лига": log["League"].map(lambda c: LEAGUES[c][0] if c in LEAGUES else c),
                "  ": log["Team"].map(lambda t: logo_uri(logo_path(t))),
                "Залог": log["Team"].map(bg),
                "Мач": log["HomeTeam"].map(bg) + " – " + log["AwayTeam"].map(bg),
                "Резултат": result,
                "Трябваше": log["need"],
                "Най-добър": log["best_odds"],
                "Стойност": np.where(log["best_odds"] >= log["need"], "✓", "—"),
                "Спрямо затварянето": log["clv"] * 100 if "clv" in log else np.nan,
            }).iloc[::-1], hide_index=True, width="stretch", column_config={
                " ": st.column_config.ImageColumn(width=40),
                "  ": st.column_config.ImageColumn(width=40),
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
1. Натисни **Обнови данните** (2–3 пъти седмично, например вторник и петък).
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
