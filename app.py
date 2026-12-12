"""Streamlit web interface for the Automated Skill and Resume Matching Engine.

Run:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import html
import json
import time
from dataclasses import asdict
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from matcher import MatchConfig, MatchEngine, ParseError, extract_text, gap_report_markdown, verdict
from matcher.preprocess import normalize_text

ROOT = Path(__file__).parent
JOBS_DIR = ROOT / "data" / "jobs"
SAMPLE_DIR = ROOT / "data" / "sample" / "resumes"
REPORTS_DIR = ROOT / "reports"
FILE_TYPES = {".pdf", ".docx", ".txt"}

st.set_page_config(page_title="SkillMatch · Resume Matching Engine", page_icon="🧩", layout="wide")

# Verdict -> (main colour, light colour) (same bands as matcher.report.VERDICT_BANDS)
VERDICT_COLORS = {
    "Strong match": ("#059669", "#34D399"),
    "Good match": ("#0284C7", "#38BDF8"),
    "Partial match": ("#D97706", "#FBBF24"),
    "Weak match": ("#E11D48", "#FB7185"),
}
STATUS_COLORS = {"Matched": "#10B981", "Related skill": "#818CF8", "Missing": "#FB7185"}
CHART_FONT = "Plus Jakarta Sans"

# Injected with st.markdown: st.html drops a block that contains only <style>.
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root {
  --ink: #1B1838; --muted: #6E6A8F; --line: #E9E5F7;
  --violet: #7C3AED; --indigo: #4F46E5; --fuchsia: #DB2777; --cyan: #06B6D4;
  --grad: linear-gradient(100deg, #7C3AED 0%, #C026D3 55%, #DB2777 100%);
  --grad-cool: linear-gradient(120deg, #7C3AED, #06B6D4);
  --shadow: 0 1px 2px rgba(27,24,56,.04), 0 10px 30px -14px rgba(76,29,149,.22);
  --shadow-lg: 0 2px 4px rgba(27,24,56,.04), 0 24px 50px -22px rgba(76,29,149,.45);
}

/* ---------- page ---------- */
[data-testid="stApp"] {
  background:
    radial-gradient(1100px 520px at 105% -8%, rgba(167,139,250,.22), transparent 60%),
    radial-gradient(800px 480px at -12% 35%, rgba(34,211,238,.10), transparent 60%),
    radial-gradient(700px 420px at 60% 110%, rgba(244,114,182,.10), transparent 60%),
    #F8F7FD;
  background-attachment: fixed;
}
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1300px; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4, h5 { font-family: 'Sora', 'Plus Jakarta Sans', sans-serif !important; letter-spacing: -.02em; }

/* ---------- tabs: one white pill bar ---------- */
[data-testid="stTabs"] [role="tablist"] {
  gap: .3rem; background: rgba(255,255,255,.85); border: 1px solid var(--line) !important; border-radius: 999px;
  padding: .35rem; width: fit-content; max-width: 100%; box-shadow: var(--shadow); backdrop-filter: blur(8px);
}
[data-testid="stTabs"] [role="tablist"]::before, [data-testid="stTabs"] [role="tablist"]::after { display: none; }
[data-testid="stTabs"] .react-aria-SelectionIndicator { display: none; }
[data-testid="stTab"] { border-radius: 999px; padding: .55rem 1.2rem; height: auto; transition: all .18s ease;
  border: none !important; }
[data-testid="stTab"] p { font-weight: 600; color: var(--muted); }
[data-testid="stTab"]:hover p { color: var(--violet); }
[data-testid="stTab"][aria-selected="true"] { background: var(--grad); box-shadow: 0 8px 20px -8px rgba(192,38,211,.7); }
[data-testid="stTab"][aria-selected="true"] p, [data-testid="stTab"][aria-selected="true"] span { color: #fff !important; }
[data-testid="stTabPanel"] { padding-top: 1.4rem; }

/* ---------- buttons ---------- */
[data-testid="stBaseButton-primary"] {
  background: var(--grad); border: none; padding: .6rem 1.4rem; font-weight: 700;
  box-shadow: 0 10px 24px -10px rgba(192,38,211,.8); transition: transform .15s ease, box-shadow .15s ease, filter .15s;
}
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
  transform: translateY(-2px); filter: brightness(1.06); box-shadow: 0 16px 30px -12px rgba(192,38,211,.9);
}
[data-testid="stBaseButton-primary"]:disabled { background: #D9D4EE; box-shadow: none; }
[data-testid="stMain"] [data-testid="stBaseButton-secondary"] { background: #fff; }

/* segmented controls */
[data-testid="stMain"] button[data-variant="segmented_control"] { background: #fff; font-weight: 600; }
[data-testid="stMain"] button[data-variant="segmented_control"][aria-checked="true"] {
  background: linear-gradient(100deg, #F3EEFF, #FCE7F6); color: #6D28D9; border-color: #C4B5FD;
}

/* ---------- input panels (containers with key panel_*) ---------- */
[class*="st-key-panel_"] {
  background: linear-gradient(#fff, #fff) padding-box, linear-gradient(120deg, #C4B5FD, #F5D0FE 50%, #A5F3FC) border-box;
  border: 1.5px solid transparent !important; border-radius: 22px; padding: 1.3rem 1.4rem 1.1rem 1.4rem;
  box-shadow: var(--shadow);
}
.panel-title { display:flex; align-items:center; gap:.65rem; font-family:'Sora',sans-serif; font-weight:700;
  font-size:1.15rem; color:var(--ink); }
.panel-title .num { width:30px; height:30px; border-radius:10px; display:grid; place-items:center; color:#fff;
  font-size:.9rem; background: var(--grad); box-shadow: 0 6px 14px -6px rgba(192,38,211,.8); }
.panel-title .hint { margin-left:auto; font-family:'Plus Jakarta Sans',sans-serif; font-size:.72rem; font-weight:600;
  color:var(--muted); background:#F4F1FD; border-radius:999px; padding:.2rem .6rem; }

[data-testid="stMain"] [data-testid="stExpander"] details { background: #FBFAFF; }
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"] { background: #FBFAFF; border: 1.5px dashed #D6CCF7; }

/* ---------- metrics ---------- */
[data-testid="stMain"] [data-testid="stMetric"] { background:#fff; box-shadow: var(--shadow); border-color: var(--line); }
[data-testid="stMetricValue"] > div {
  font-family:'Sora',sans-serif; font-weight:800; background: var(--grad); -webkit-background-clip:text;
  background-clip:text; color:transparent;
}
[data-testid="stMetricLabel"] p { font-weight:600; color: var(--muted); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: radial-gradient(400px 300px at 0% 0%, rgba(124,58,237,.45), transparent 70%),
              radial-gradient(300px 300px at 100% 100%, rgba(219,39,119,.25), transparent 70%), #14112B;
}
.brand { display:flex; align-items:center; gap:.75rem; margin:.2rem 0 .6rem 0; }
.brand-logo { width:44px; height:44px; border-radius:14px; display:grid; place-items:center; color:#fff;
  font-family:'Sora',sans-serif; font-weight:800; font-size:1.25rem; background: var(--grad);
  box-shadow: 0 10px 24px -8px rgba(219,39,119,.8); }
.brand-name { font-family:'Sora',sans-serif; font-weight:800; font-size:1.3rem; color:#fff; line-height:1.1; }
.brand-name span { background: linear-gradient(90deg,#C4B5FD,#F9A8D4); -webkit-background-clip:text; background-clip:text; color:transparent; }
.brand-sub { font-size:.75rem; color:#A9A3D6; }
.side-card { background: rgba(255,255,255,.06); border:1px solid rgba(255,255,255,.1); border-radius:16px;
  padding:.9rem 1rem; font-size:.8rem; color:#CFCAF2; line-height:1.65; }
.side-card b { color:#fff; }
.side-card .who { display:flex; flex-direction:column; gap:.15rem; margin-top:.45rem; }
.side-card .who span::before { content:"●"; color:#F472B6; font-size:.55rem; margin-right:.45rem; vertical-align:middle; }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border-radius:28px; padding:2.3rem 2.5rem 2rem 2.5rem; color:#fff;
  background: linear-gradient(125deg, #1E1147 0%, #3B1A7A 45%, #5B21B6 100%);
  box-shadow: 0 30px 60px -30px rgba(59,26,122,.9); margin-bottom: 1.6rem; isolation:isolate; }
.hero .orb { position:absolute; border-radius:50%; filter: blur(50px); z-index:-1; opacity:.75; }
.hero .o1 { width:340px; height:340px; background:#DB2777; right:-60px; top:-120px; animation: float 11s ease-in-out infinite; }
.hero .o2 { width:300px; height:300px; background:#06B6D4; right:260px; bottom:-200px; animation: float 14s ease-in-out infinite reverse; }
.hero .o3 { width:220px; height:220px; background:#8B5CF6; left:-80px; top:-60px; animation: float 12s ease-in-out infinite; }
@keyframes float { 0%,100% { transform: translate(0,0) scale(1); } 50% { transform: translate(-30px,25px) scale(1.12); } }
.hero .grid { position:absolute; inset:0; z-index:-1; opacity:.18;
  background-image: linear-gradient(rgba(255,255,255,.25) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.25) 1px, transparent 1px);
  background-size: 36px 36px; mask-image: radial-gradient(ellipse at 70% 30%, #000 10%, transparent 70%); }
.eyebrow { display:inline-flex; align-items:center; gap:.45rem; font-size:.75rem; font-weight:700; letter-spacing:.06em;
  text-transform:uppercase; background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22);
  border-radius:999px; padding:.3rem .8rem; margin-bottom:1rem; }
.eyebrow .dot { width:7px; height:7px; border-radius:50%; background:#34D399; box-shadow:0 0 0 4px rgba(52,211,153,.25);
  animation: pulse 2s infinite; }
@keyframes pulse { 50% { box-shadow:0 0 0 7px rgba(52,211,153,0); } }
.hero h1 { color:#fff; font-family:'Sora',sans-serif !important; font-size:2.6rem; font-weight:800; line-height:1.1;
  margin:0 0 .7rem 0; padding:0; letter-spacing:-.03em; max-width: 760px; }
.hero h1 .glow { background: linear-gradient(90deg, #67E8F9, #C4B5FD 45%, #F9A8D4); -webkit-background-clip:text;
  background-clip:text; color:transparent; }
.hero p { color:rgba(255,255,255,.8); margin:0; font-size:1.02rem; max-width:680px; line-height:1.6; }
.pipeline { display:flex; flex-wrap:wrap; align-items:center; gap:.45rem; margin-top:1.3rem; font-size:.8rem; font-weight:600; }
.pipeline .step { background:rgba(255,255,255,.1); border:1px solid rgba(255,255,255,.16); border-radius:999px; padding:.32rem .8rem; }
.pipeline .arrow { color:#C4B5FD; }
.hero-stats { display:grid; grid-template-columns:repeat(4, minmax(0,1fr)); gap:.8rem; margin-top:1.5rem; }
.hero-stat { background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.16); backdrop-filter: blur(10px);
  border-radius:18px; padding:.85rem 1rem; }
.hero-stat b { display:block; font-family:'Sora',sans-serif; font-size:1.55rem; font-weight:800; line-height:1.2; }
.hero-stat span { font-size:.76rem; color:rgba(255,255,255,.72); }
@media (max-width: 900px) { .hero-stats { grid-template-columns:repeat(2, minmax(0,1fr)); } .hero h1 { font-size:2rem; } }

/* ---------- cards ---------- */
.card { background:#fff; border:1px solid var(--line); border-radius:20px; padding:1.2rem 1.3rem; box-shadow: var(--shadow);
  height:100%; transition: transform .18s ease, box-shadow .18s ease; position:relative; overflow:hidden; }
.card:hover { transform: translateY(-2px); box-shadow: var(--shadow-lg); }
.card h4 { margin:0 0 .8rem 0; padding:0; font-size:.98rem; font-weight:700; color:var(--ink); display:flex; align-items:center; gap:.55rem; }
.card .ic { width:30px; height:30px; border-radius:10px; display:grid; place-items:center; font-size:.95rem; }
.card.accent::before { content:""; position:absolute; left:0; right:0; top:0; height:4px; background: var(--accent); }
.count { margin-left:auto; font-size:.75rem; font-weight:800; border-radius:999px; padding:.15rem .6rem; }
.section-title { display:flex; align-items:center; gap:.6rem; font-family:'Sora',sans-serif; font-weight:700; font-size:1.2rem;
  margin:1.8rem 0 .9rem 0; color:var(--ink); letter-spacing:-.01em; }
.section-title::before { content:""; width:6px; height:22px; border-radius:6px; background: var(--grad); }
.muted { color:var(--muted); font-size:.85rem; }

/* ---------- score ring ---------- */
@property --val { syntax: '<number>'; inherits: true; initial-value: 0; }
@keyframes fill { from { --val: 0; } }
.ring { --size: 196px; width:var(--size); height:var(--size); border-radius:50%; margin:0 auto; position:relative;
  background: conic-gradient(var(--c2) 0%, var(--c) calc(var(--val) * 1%), #EEEBF8 0);
  display:grid; place-items:center; animation: fill 1.4s cubic-bezier(.2,.8,.2,1);
  filter: drop-shadow(0 14px 22px color-mix(in srgb, var(--c) 35%, transparent)); }
.ring-inner { width:calc(var(--size) - 30px); height:calc(var(--size) - 30px); border-radius:50%; background:#fff;
  display:flex; flex-direction:column; align-items:center; justify-content:center; box-shadow: inset 0 3px 12px rgba(27,24,56,.07); }
.ring-num { font-family:'Sora',sans-serif; font-size:calc(var(--size) * .24); font-weight:800; color:var(--ink); line-height:1; letter-spacing:-.04em; }
.ring-num small { font-size:.45em; color:var(--muted); margin-left:2px; }
.ring-label { margin-top:.45rem; font-size:.75rem; font-weight:800; color:var(--c); letter-spacing:.02em;
  background:color-mix(in srgb, var(--c) 11%, white); padding:.2rem .7rem; border-radius:999px; }
.score-card { text-align:center; display:flex; flex-direction:column; justify-content:center;
  background: radial-gradient(260px 200px at 50% 30%, color-mix(in srgb, var(--c) 9%, white), #fff 75%); }
.score-card .who { margin-top:1rem; font-weight:700; color:var(--ink); font-size:.95rem; }
.score-card .meta { font-size:.76rem; color:var(--muted); margin-top:.15rem; }

/* ---------- component bars ---------- */
.comp { margin-bottom:1.05rem; }
.comp:last-child { margin-bottom:.2rem; }
.comp-top { display:flex; justify-content:space-between; align-items:baseline; font-size:.9rem; font-weight:700; color:var(--ink); }
.comp-top .w { font-weight:600; color:#9A96B8; font-size:.72rem; margin-left:.4rem; background:#F4F1FD; padding:.1rem .45rem; border-radius:999px; }
.comp-top .v { font-family:'Sora',sans-serif; font-size:1.05rem; }
.bar { height:12px; background:#EFECF9; border-radius:999px; overflow:hidden; margin-top:.45rem; }
.bar > div { height:100%; border-radius:999px; animation: grow 1.2s cubic-bezier(.2,.8,.2,1);
  box-shadow: inset 0 -2px 0 rgba(0,0,0,.08); }
@keyframes grow { from { width:0; } }
.comp-sub { font-size:.74rem; color:#9A96B8; margin-top:.3rem; }

/* ---------- chips ---------- */
.chips { display:flex; flex-wrap:wrap; gap:.4rem; }
.chip { display:inline-flex; align-items:center; gap:.35rem; font-size:.8rem; font-weight:600; padding:.28rem .7rem;
  border-radius:999px; border:1px solid; transition: transform .12s ease; }
.chip:hover { transform: translateY(-1px); }
.chip::before { content:""; width:6px; height:6px; border-radius:50%; background: currentColor; opacity:.7; }
.chip-green  { background:#ECFDF5; color:#047857; border-color:#A7F3D0; }
.chip-red    { background:#FFF1F2; color:#BE123C; border-color:#FECDD3; }
.chip-amber  { background:#FFFBEB; color:#B45309; border-color:#FDE68A; }
.chip-indigo { background:#EEF2FF; color:#4338CA; border-color:#C7D2FE; }
.chip-gray   { background:#F7F6FB; color:#57536F; border-color:#E6E3F0; }
.none { color:#A8A4C2; font-size:.82rem; font-style:italic; }

/* ---------- podium ---------- */
.podium { text-align:center; padding-top:1.4rem; }
.podium .medal { font-size:2rem; line-height:1; }
.podium .name { font-weight:700; margin:.5rem 0 0 0; font-size:.95rem; word-break:break-all; color:var(--ink); }
.podium .ring { --size:140px; margin-top:1rem; }
.podium .ring-label { font-size:.66rem; padding:.15rem .55rem; }
.ring-label { white-space:nowrap; }
.podium .facts { display:flex; justify-content:center; gap:1.6rem; margin-top:1rem; font-size:.75rem; color:var(--muted); }
.podium .facts b { display:block; font-family:'Sora',sans-serif; font-size:1.2rem; color:var(--ink); }
.podium .miss { margin-top:.8rem; font-size:.78rem; color:var(--muted); background:#FAF9FE; border-radius:12px; padding:.45rem .6rem; }
.podium.first { background: linear-gradient(#fff,#fff) padding-box, var(--grad) border-box; border:2px solid transparent; }
.ribbon { position:absolute; top:14px; right:-34px; transform:rotate(40deg); background: var(--grad); color:#fff;
  font-size:.65rem; font-weight:800; letter-spacing:.08em; padding:.25rem 2.4rem; text-transform:uppercase; }

/* ---------- welcome ---------- */
.welcome { text-align:center; padding:2.6rem 1rem 2.2rem 1rem; border-radius:24px; background:rgba(255,255,255,.7);
  border:1.5px dashed #D6CCF7; }
.welcome .big { width:64px; height:64px; margin:0 auto; border-radius:20px; display:grid; place-items:center; font-size:1.8rem;
  background: linear-gradient(135deg,#EDE9FE,#FCE7F3); box-shadow: 0 10px 24px -12px rgba(124,58,237,.6); }
.welcome h3 { margin:.9rem 0 .25rem 0; font-weight:800; font-size:1.3rem; }
.steps { display:flex; justify-content:center; flex-wrap:wrap; gap:.8rem; margin-top:1.3rem; }
.steps div { background:#fff; border:1px solid var(--line); border-radius:16px; padding:.7rem 1rem; font-size:.85rem;
  font-weight:600; box-shadow: var(--shadow); display:flex; align-items:center; gap:.55rem; }
.steps b { width:24px; height:24px; border-radius:8px; display:grid; place-items:center; color:#fff; font-size:.75rem; background: var(--grad); }

/* ---------- skill highlighter ---------- */
.hl { line-height:2.5; font-size:1rem; background:#fff; border:1px solid var(--line); border-radius:20px; padding:1.3rem 1.5rem; box-shadow: var(--shadow); }
.hl mark { background: linear-gradient(120deg,#EDE9FE,#FCE7F3); border:1px solid #DDD6FE; border-radius:8px; padding:.15rem .45rem; color:#3B0764; font-weight:600; white-space:nowrap; }
.hl mark sub { font-size:.6rem; font-weight:800; color:#C026D3; margin-left:.3rem; text-transform:uppercase; letter-spacing:.04em; }

/* ---------- about ---------- */
.how { display:grid; grid-template-columns:repeat(5, minmax(0,1fr)); gap:.9rem; }
@media (max-width: 1100px) { .how { grid-template-columns:repeat(2, minmax(0,1fr)); } }
.how .card .n { width:34px; height:34px; border-radius:11px; display:grid; place-items:center; color:#fff; font-family:'Sora',sans-serif;
  font-weight:800; background: var(--grad); margin-bottom:.7rem; font-size:.9rem; box-shadow: 0 8px 18px -8px rgba(192,38,211,.8); }
.how .card p, .card p.muted { margin:0; font-size:.85rem; color:#55516F; line-height:1.55; }
.formula { font-family: ui-monospace, 'Cascadia Code', Consolas, monospace; background: linear-gradient(135deg,#1B1638,#2A1F5C);
  color:#E9E5FF; border-radius:18px; padding:1.2rem 1.4rem; font-size:.9rem; line-height:1.85; box-shadow: var(--shadow-lg); }
.formula .k { color:#67E8F9; font-weight:700; } .formula .c { color:#8F89B8; } .formula .n { color:#F9A8D4; }
</style>
"""


# --------------------------------------------------------------------------- engine
@st.cache_resource(show_spinner="Loading NLP models (first run downloads Sentence-BERT)...")
def get_engine(config_json: str) -> MatchEngine:
    return MatchEngine(MatchConfig(**json.loads(config_json)))


def sidebar_config() -> MatchConfig:
    with st.sidebar:
        st.html("""
        <div class="brand"><div class="brand-logo">S</div>
          <div><div class="brand-name">Skill<span>Match</span></div><div class="brand-sub">Resume ↔ Job matching engine</div></div>
        </div>""")
        st.subheader("Settings", divider="violet")
        use_sbert = st.toggle("Sentence-BERT (semantic)", value=True,
                              help="Needs the sentence-transformers package. Falls back to TF-IDF if missing.")
        anonymize = st.toggle("Anonymise resumes", value=True,
                              help="Removes e-mails, phone numbers, links and lines such as gender or date of birth before scoring.")
        with st.expander("Score weights", icon=":material/tune:"):
            w_skills = st.slider("Skill match", 0.0, 1.0, 0.40, 0.05)
            w_sem = st.slider("Semantic (SBERT)", 0.0, 1.0, 0.30, 0.05)
            w_tfidf = st.slider("TF-IDF", 0.0, 1.0, 0.30, 0.05)
            focus = st.slider("Focus vs coverage", 0.0, 1.0, 0.5, 0.1,
                              help="0 = only 'does the resume cover the job's skills'; higher also rewards resumes centred on this job.")
            pref = st.slider("Weight of 'nice to have' skills", 0.0, 1.0, 0.5, 0.1)
    return MatchConfig(w_skills=w_skills, w_semantic=w_sem, w_tfidf=w_tfidf, focus_weight=focus,
                       preferred_weight=pref, use_sbert=use_sbert, anonymize=anonymize)


def sidebar_footer():
    with st.sidebar:
        st.write("")
        st.html("""<div class="side-card"><b>AI Semester Project</b><br>BSCS-F24-A · Air University Multan
            <div class="who"><span>Zainab Rehman</span><span>Ayesha Zafar</span><span>Hooria Sajjad Khan</span></div></div>""")
        st.caption("Decision support only: a recruiter reviews every candidate.")


# --------------------------------------------------------------------------- html pieces
def esc(x) -> str:
    return html.escape(str(x))


def digest(*parts) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(str(p).encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()


def chips(items, tone: str) -> str:
    if not items:
        return "<span class='none'>none</span>"
    return "<div class='chips'>" + "".join(f"<span class='chip chip-{tone}'>{esc(i)}</span>" for i in items) + "</div>"


def ring_vars(score: float) -> str:
    c, c2 = VERDICT_COLORS[verdict(score)]
    return f"--val:{max(0.0, min(100.0, score)):.1f};--c:{c};--c2:{c2};"


def ring(score: float) -> str:
    return (f"<div class='ring' style='{ring_vars(score)}'><div class='ring-inner'>"
            f"<div class='ring-num'>{score:.0f}<small>%</small></div>"
            f"<div class='ring-label'>{esc(verdict(score))}</div></div></div>")


def panel_title(num: int, title: str, hint: str):
    st.html(f"<div class='panel-title'><span class='num'>{num}</span>{esc(title)}<span class='hint'>{esc(hint)}</span></div>")


def section(title: str):
    st.html(f"<div class='section-title'>{esc(title)}</div>")


def hero(n_skills: int):
    st.html(f"""
    <div class="hero"><div class="orb o1"></div><div class="orb o2"></div><div class="orb o3"></div><div class="grid"></div>
      <div class="eyebrow"><span class="dot"></span>NLP · spaCy · Sentence-BERT</div>
      <h1>Find the right candidate, <span class="glow">and see exactly why.</span></h1>
      <p>Upload a resume and a job description. The engine extracts skills with NLP, scores the match,
         ranks candidates and explains every gap, without looking at name, gender or age.</p>
      <div class="pipeline">
        <span class="step">📄 Parse PDF / DOCX</span><span class="arrow">→</span>
        <span class="step">🧹 Clean &amp; anonymise</span><span class="arrow">→</span>
        <span class="step">🏷️ Skill NER</span><span class="arrow">→</span>
        <span class="step">🧠 TF-IDF + Sentence-BERT</span><span class="arrow">→</span>
        <span class="step">📊 Score &amp; explain</span>
      </div>
      <div class="hero-stats">
        <div class="hero-stat"><b>{n_skills}</b><span>skills in the taxonomy</span></div>
        <div class="hero-stat"><b>800+</b><span>synonyms recognised</span></div>
        <div class="hero-stat"><b>0.88</b><span>Precision@5 on real resumes</span></div>
        <div class="hero-stat"><b>&lt; 25 ms</b><span>per resume (without SBERT)</span></div>
      </div>
    </div>""")


def component_bar(label: str, value: float | None, weight: float, sub: str, grad: str) -> str:
    if value is None:
        return (f"<div class='comp'><div class='comp-top'><div>{esc(label)}</div><div class='muted'>off</div></div>"
                f"<div class='bar'></div><div class='comp-sub'>{esc(sub)}</div></div>")
    pct = 100 * value
    return (f"<div class='comp'><div class='comp-top'><div>{esc(label)}<span class='w'>weight {weight:.0%}</span></div>"
            f"<div class='v'>{pct:.0f}%</div></div>"
            f"<div class='bar'><div style='width:{pct:.1f}%;background:{grad}'></div></div>"
            f"<div class='comp-sub'>{esc(sub)}</div></div>")


def skill_card(icon: str, title: str, items, tone: str, accent: str, soft: str) -> str:
    return (f"<div class='card accent' style='--accent:{accent}'><h4><span class='ic' style='background:{soft}'>{icon}</span>"
            f"{esc(title)}<span class='count' style='background:{soft};color:{accent}'>{len(items)}</span></h4>"
            f"{chips(items, tone)}</div>")


def style_chart(chart):
    return (chart.configure(font=CHART_FONT)
            .configure_axis(labelColor="#6E6A8F", titleColor="#6E6A8F", labelFontSize=12, titleFontWeight=600,
                            domain=False, tickColor="#E9E5F7", gridColor="#EFECF9")
            .configure_legend(labelColor="#55516F", labelFontSize=12, symbolType="circle")
            .configure_view(strokeWidth=0))


# --------------------------------------------------------------------------- input helpers
def read_upload(upload) -> str | None:
    try:
        return extract_text(upload, upload.name)
    except ParseError as exc:
        st.error(f"{upload.name}: {exc}")
        return None


def sample_files() -> list[Path]:
    return sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix in FILE_TYPES)


def job_input(key: str) -> str:
    """Pick a bundled job description, upload one, or paste text."""
    jobs = sorted(p.stem for p in JOBS_DIR.glob("*.txt"))
    source = st.segmented_control("Job description source", ["Example job", "Paste text", "Upload file"],
                                  default="Example job", key=f"{key}_src") or "Example job"
    if source == "Example job":
        default = jobs.index("data_scientist") if "data_scientist" in jobs else 0
        name = st.selectbox("Example job", jobs, index=default,
                            format_func=lambda s: s.replace("_", " ").title(), key=f"{key}_sel")
        text = (JOBS_DIR / f"{name}.txt").read_text(encoding="utf-8")
        with st.expander("Show job description", icon=":material/description:"):
            st.text(text)
        return text
    if source == "Upload file":
        up = st.file_uploader("Job description file", type=["pdf", "docx", "txt"], key=f"{key}_up")
        return (read_upload(up) or "") if up else ""
    return st.text_area("Paste the job description", height=220, key=f"{key}_txt",
                        placeholder="Paste the full job ad here: responsibilities, required and nice-to-have skills…")


# --------------------------------------------------------------------------- result views
def category_chart(engine: MatchEngine, result, key: str):
    related_needs = {need for need, _ in result.related_skills}
    rows = [(s, "Matched") for s in result.matched_skills]
    rows += [(s, "Related skill" if s in related_needs else "Missing")
             for s in list(result.missing_required) + list(result.missing_preferred)]
    if not rows:
        st.caption("The job description has no recognised skills.")
        return
    df = pd.DataFrame([{
        "Category": getattr(engine.taxonomy.skills.get(s), "category", "Other"),
        "Status": status, "Skill": s,
    } for s, status in rows])
    agg = df.groupby(["Category", "Status"]).agg(Skills=("Skill", "count"),
                                                 Names=("Skill", lambda x: ", ".join(sorted(x)))).reset_index()
    order = df.groupby("Category").size().sort_values(ascending=False).index.tolist()
    chart = alt.Chart(agg).mark_bar(cornerRadius=6, height=20).encode(
        y=alt.Y("Category:N", sort=order, title=None, axis=alt.Axis(labelLimit=180)),
        x=alt.X("Skills:Q", title="Job skills", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Status:N", title=None,
                        scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
                        legend=alt.Legend(orient="top")),
        order=alt.Order("Status:N", sort="descending"),
        tooltip=["Category", "Status", "Skills", alt.Tooltip("Names", title="Which")],
    ).properties(height=36 * len(order) + 30)
    st.altair_chart(style_chart(chart), width="stretch", key=f"{key}_cat")


def show_result(engine: MatchEngine, config: MatchConfig, result, job, key: str):
    left, right = st.columns([1, 1.6], gap="medium")
    with left:
        st.html(f"<div class='card score-card' style='{ring_vars(result.score)}'>{ring(result.score)}"
                f"<div class='who'>{esc(result.candidate_id)}</div>"
                f"<div class='meta'>scored in {result.elapsed_ms:.0f} ms</div></div>")
    with right:
        cov = "n/a" if result.coverage is None else f"{100 * result.coverage:.0f}%"
        foc = "n/a" if result.focus is None else f"{100 * result.focus:.0f}%"
        bars = [
            component_bar("Skill match", result.skill_score, config.w_skills,
                          f"covers {cov} of the job's skills · {foc} of the resume is about this job",
                          "linear-gradient(90deg,#7C3AED,#C026D3)"),
            component_bar("Semantic similarity", result.semantic_score, config.w_semantic,
                          "Sentence-BERT: how close the meaning of resume and job is",
                          "linear-gradient(90deg,#0891B2,#22D3EE)"),
            component_bar("Keyword similarity", result.tfidf_score, config.w_tfidf,
                          "TF-IDF cosine on lemmatised, skill-normalised text",
                          "linear-gradient(90deg,#DB2777,#F472B6)"),
        ]
        st.html("<div class='card'><h4><span class='ic' style='background:#F3EEFF'>📐</span>How the score is built</h4>"
                + "".join(bars) + "</div>")

    section("Skill gap analysis")
    c1, c2, c3 = st.columns(3, gap="small")
    c1.html(skill_card("✅", "Matched skills", result.matched_skills, "green", "#059669", "#D1FAE5"))
    c2.html(skill_card("🚫", "Missing required", result.missing_required, "red", "#E11D48", "#FFE4E6"))
    c3.html(skill_card("✨", "Missing nice-to-have", result.missing_preferred, "amber", "#D97706", "#FEF3C7"))
    if result.related_skills:
        st.html("<div style='height:.8rem'></div>" + skill_card(
            "🔗", "Partly covered by a related skill",
            [f"{need} ← has {have}" for need, have in result.related_skills], "indigo", "#4F46E5", "#E0E7FF"))

    g1, g2 = st.columns([1.4, 1], gap="medium")
    with g1:
        section("Coverage by skill category")
        category_chart(engine, result, key)
    with g2:
        section("Other skills in the resume")
        st.html(f"<div class='card'>{chips(result.extra_skills, 'gray')}</div>")

    st.write("")
    report = gap_report_markdown(result, job)
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("Skill-gap report (.md)", report, file_name=f"gap_report_{result.candidate_id}.md",
                       icon=":material/download:", on_click="ignore", key=f"{key}_md", width="stretch", type="primary")
    d2.download_button("Result (.json)", json.dumps(asdict(result), indent=2),
                       file_name=f"match_{result.candidate_id}.json", icon=":material/data_object:",
                       on_click="ignore", key=f"{key}_json", width="stretch")


def welcome(icon: str, title: str, text: str, steps: list[str]):
    st.html(f"""<div class="welcome"><div class="big">{icon}</div><h3>{esc(title)}</h3>
        <div class="muted">{esc(text)}</div>
        <div class="steps">{''.join(f'<div><b>{i}</b>{esc(s)}</div>' for i, s in enumerate(steps, 1))}</div></div>""")


# --------------------------------------------------------------------------- pages
def page_single(engine: MatchEngine, config: MatchConfig, config_json: str):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="panel_resume"):
        panel_title(1, "Resume", "PDF · DOCX · TXT")
        mode = st.segmented_control("Resume source", ["Sample resume", "Upload file", "Paste text"],
                                    default="Sample resume", key="single_mode") or "Sample resume"
        resume_text, resume_id = "", "resume"
        if mode == "Upload file":
            up = st.file_uploader("Resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"])
            if up:
                resume_text, resume_id = read_upload(up) or "", up.name
        elif mode == "Paste text":
            resume_text = st.text_area("Paste resume text", height=220, placeholder="Paste the resume text here…")
        else:
            samples = [p.name for p in sample_files()]
            if samples:
                pick = st.selectbox("Sample resume (synthetic)", samples)
                resume_text, resume_id = extract_text(SAMPLE_DIR / pick), pick
                with st.expander("Show resume text", icon=":material/description:"):
                    st.text(resume_text)
            else:
                st.info("Run `python scripts/make_sample_data.py` to create sample resumes.")
    with right, st.container(key="panel_job"):
        panel_title(2, "Job", "14 examples")
        job_text = job_input("single")

    sig = digest(resume_id, resume_text, job_text, config_json)
    ready = bool(resume_text.strip() and job_text.strip())
    st.write("")
    if st.button("Match resume to job", type="primary", icon=":material/bolt:", disabled=not ready):
        with st.spinner("Analysing…"):
            result = engine.match(resume_text, job_text, resume_id)
            st.session_state["single"] = {"sig": sig, "result": result, "job": engine.prepare_job(job_text)}

    saved = st.session_state.get("single")
    st.write("")
    if saved and saved["sig"] == sig:
        show_result(engine, config, saved["result"], saved["job"], key="single")
    else:
        welcome("🎯", "Ready when you are",
                "Pick a resume and a job description, then press Match.",
                ["Choose or upload a resume", "Choose a job", "Get a score and a gap report"])


def page_rank(engine: MatchEngine, config: MatchConfig, config_json: str):
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="panel_candidates"):
        panel_title(1, "Candidates", "many files at once")
        use_samples = st.toggle(f"Use the {len(sample_files())} bundled synthetic sample resumes", value=True)
        uploads = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    with right, st.container(key="panel_rankjob"):
        panel_title(2, "Job", "14 examples")
        job_text = job_input("rank")

    resumes = [(p.name, p) for p in sample_files()] if use_samples else []
    resumes += [(u.name, u) for u in uploads or []]
    sig = digest([n for n, _ in resumes], [getattr(u, "size", 0) for u in uploads or []], job_text, config_json)

    st.write("")
    if st.button(f"Rank {len(resumes)} candidates", type="primary", icon=":material/leaderboard:",
                 disabled=not (resumes and job_text.strip())):
        start = time.perf_counter()
        texts, failed = [], []
        bar = st.progress(0.0, text="Reading files…")
        for i, (name, src) in enumerate(resumes, 1):
            try:
                texts.append((name, extract_text(src, name)))
            except ParseError as exc:
                failed.append(f"{name}: {exc}")
            bar.progress(i / len(resumes), text=f"Reading files… {i}/{len(resumes)}")
        bar.progress(1.0, text="Scoring…")
        results = engine.rank(texts, job_text)
        bar.empty()
        st.session_state["rank"] = {"sig": sig, "results": results, "failed": failed,
                                    "total": time.perf_counter() - start, "job": engine.prepare_job(job_text)}

    saved = st.session_state.get("rank")
    st.write("")
    if not (saved and saved["sig"] == sig):
        welcome("🏆", "Rank a whole pile of resumes",
                "Use the sample resumes or upload your own, choose a job and press Rank.",
                ["Add candidates", "Choose a job", "See the leaderboard"])
        return

    results, total = saved["results"], saved["total"]
    for f in saved["failed"]:
        st.warning(f)
    if not results:
        st.error("No resume could be read.")
        return

    strong = sum(r.score >= 60 for r in results)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Candidates ranked", len(results), border=True)
    m2.metric("Strong matches", strong, border=True)
    m3.metric("Top score", f"{results[0].score:.0f}%", border=True)
    m4.metric("Time per resume", f"{1000 * total / len(results):.0f} ms", border=True,
              help="Including file parsing.")

    section("Top candidates")
    medals = ["🥇", "🥈", "🥉"]
    cols = st.columns(3, gap="medium")
    for i, (col, r) in enumerate(zip(cols, results[:3])):
        miss = ", ".join(r.missing_required[:3]) or "nothing required"
        col.html(f"""<div class="card podium {'first' if i == 0 else ''}">
            {'<div class="ribbon">Top pick</div>' if i == 0 else ''}
            <div class="medal">{medals[i]}</div><div class="name">{esc(r.candidate_id)}</div>
            {ring(r.score)}
            <div class="facts"><div><b>{len(r.matched_skills)}</b>matched</div>
                <div><b>{len(r.missing_required)}</b>missing</div></div>
            <div class="miss">Missing: {esc(miss)}</div></div>""")

    table = pd.DataFrame([{
        "Rank": r.rank, "Candidate": r.candidate_id, "Score %": round(r.score, 1), "Verdict": verdict(r.score),
        "Matched": len(r.matched_skills),
        "Missing required": ", ".join(r.missing_required[:6]) + ("…" if len(r.missing_required) > 6 else ""),
    } for r in results])

    section("Score distribution")
    top = table.head(20)
    chart = alt.Chart(top).mark_bar(cornerRadiusEnd=7, height=18).encode(
        x=alt.X("Score %:Q", scale=alt.Scale(domain=[0, 100]), title="Match score (%)"),
        y=alt.Y("Candidate:N", sort=None, title=None, axis=alt.Axis(labelLimit=200, labelOverlap=False)),
        color=alt.Color("Verdict:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(VERDICT_COLORS), range=[c for c, _ in VERDICT_COLORS.values()])),
        tooltip=["Rank", "Candidate", "Score %", "Verdict", "Matched", "Missing required"],
    ).properties(height=28 * len(top) + 30)
    rules = alt.Chart(pd.DataFrame({"x": [20, 40, 60]})).mark_rule(strokeDash=[4, 4], color="#CFC8EC").encode(x="x:Q")
    st.altair_chart(style_chart(chart + rules), width="stretch", key="rank_chart")
    if len(results) > 20:
        st.caption(f"Showing the top 20 of {len(results)}. The full list is in the table below.")

    section("Full ranking")
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Score %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
                                "Rank": st.column_config.NumberColumn(width="small")})
    st.download_button("Download ranking (.csv)", table.to_csv(index=False), file_name="ranking.csv",
                       icon=":material/download:", on_click="ignore", type="primary")

    section("Candidate details")
    for r in results[:10]:
        with st.expander(f"#{r.rank}  {r.candidate_id}  ·  {r.score:.0f}%  ·  {verdict(r.score)}"):
            show_result(engine, config, r, saved["job"], key=f"rank_{r.rank}")


def page_extract(engine: MatchEngine):
    st.markdown("See which skills the NLP model recognises and how synonyms are mapped to one canonical skill.")
    text = st.text_area("Text", height=150, value=(
        "Built ML models and predictive modelling pipelines in Python 3 with sklearn and TensorFlow. "
        "Deployed REST APIs on AWS (EC2, S3) using Docker and k8s. Strong communication skills, team player."))
    if not text.strip():
        return
    clean = normalize_text(text)
    mentions = engine.extractor.mentions(clean)
    out, last = [], 0
    for m in mentions:
        out.append(esc(clean[last:m.start_char]))
        out.append(f"<mark title='{esc(m.skill)}'>{esc(m.text)}<sub>{esc(m.skill)}</sub></mark>")
        last = m.end_char
    out.append(esc(clean[last:]))
    section("Recognised skills")
    st.html("<div class='hl'>" + "".join(out) + "</div>")

    rows = {}
    for m in mentions:
        s = engine.taxonomy.skills[m.skill]
        rows.setdefault(m.skill, {"Skill": m.skill, "Type": s.type, "Category": s.category, "Found as": set()})
        rows[m.skill]["Found as"].add(m.text)
    if not rows:
        st.info("No skills recognised in this text.")
        return
    st.write("")
    m1, m2, m3 = st.columns(3)
    m1.metric("Skill mentions", len(mentions), border=True)
    m2.metric("Unique skills", len(rows), border=True)
    m3.metric("Categories", len({r["Category"] for r in rows.values()}), border=True)
    st.dataframe(pd.DataFrame([{**r, "Found as": ", ".join(sorted(r["Found as"]))} for r in rows.values()]),
                 hide_index=True, width="stretch")


def page_about():
    section("How it works")
    steps = [
        ("Parse", "Text is extracted from PDF (pypdf), DOCX (python-docx) or TXT, and broken characters are repaired."),
        ("Clean & anonymise", "E-mails, phones, links and lines such as gender, age, religion or CNIC are removed before scoring."),
        ("Extract skills", "A spaCy EntityRuler over a curated taxonomy maps synonyms (\"ML\", \"predictive modelling\") to one skill."),
        ("Vectorise", "TF-IDF on skill-normalised lemmas, plus Sentence-BERT (all-MiniLM-L6-v2) embeddings."),
        ("Score & explain", "A weighted hybrid score with matched, missing and related skills for every candidate."),
    ]
    st.html("<div class='how'>" + "".join(
        f"<div class='card'><div class='n'>{i}</div><h4>{esc(t)}</h4><p>{esc(d)}</p></div>"
        for i, (t, d) in enumerate(steps, 1)) + "</div>")

    section("The scoring formula")
    st.html("""<div class="formula">
      <span class="k">score</span> = <span class="n">0.40</span> · skill_match + <span class="n">0.30</span> · sbert_cosine
      + <span class="n">0.30</span> · tfidf_cosine<br>
      <span class="k">skill_match</span> = coverage<sup>0.5</sup> × focus<sup>0.5</sup><br>
      <span class="c"># IDF-weighted; required skill = 1, nice-to-have = 0.5, related skill = half credit</span><br>
      <span class="c"># components that are unavailable (e.g. SBERT not installed) are dropped and the weights re-normalised</span>
    </div>""")

    summary = REPORTS_DIR / "ranking_summary.csv"
    if summary.exists():
        section("Evaluation: ranking quality")
        names = {"keyword": "Keyword overlap", "tfidf": "TF-IDF (raw text)", "tfidf_norm": "TF-IDF (skill-normalised)",
                 "skills": "Skill match only", "hybrid": "Hybrid (ours)"}
        df = pd.read_csv(summary)
        df["Method"] = df["method"].map(names).fillna(df["method"])
        df["Ours"] = df["method"].eq("hybrid")
        c1, c2 = st.columns([1.3, 1], gap="medium")
        with c1:
            bars = alt.Chart(df).mark_bar(cornerRadiusEnd=7, height=24).encode(
                x=alt.X("P@5:Q", scale=alt.Scale(domain=[0, 1]), title="Precision@5"),
                y=alt.Y("Method:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
                color=alt.condition("datum.Ours", alt.value("#C026D3"), alt.value("#C4B5FD")),
                tooltip=["Method", alt.Tooltip("P@5:Q", format=".3f"), alt.Tooltip("P@10:Q", format=".3f"),
                         alt.Tooltip("MAP:Q", format=".3f")])
            target = alt.Chart(pd.DataFrame({"x": [0.75]})).mark_rule(strokeDash=[5, 4], color="#E11D48",
                                                                      strokeWidth=2).encode(x="x:Q")
            st.altair_chart(style_chart((bars + target).properties(height=240)), width="stretch", key="about_eval")
            st.caption("Red dashed line: the proposal's target (P@5 ≥ 0.75). 161 unique Kaggle resumes, 13 jobs.")
        with c2:
            st.dataframe(df[["Method", "P@5", "P@10", "MAP"]], hide_index=True, width="stretch",
                         column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ["P@5", "P@10", "MAP"]})
        chart_png = REPORTS_DIR / "ranking_precision.png"
        if chart_png.exists():
            with st.expander("Per-job chart from the evaluation script", icon=":material/bar_chart:"):
                st.image(str(chart_png))

    section("Responsible use")
    e1, e2, e3 = st.columns(3, gap="small")
    e1.html("<div class='card accent' style='--accent:var(--grad)'><h4><span class='ic' style='background:#F3EEFF'>🛡️</span>"
            "Anonymised</h4><p class='muted'>Personal details are stripped before scoring. A unit test checks that adding "
            "gender, age or religion does not change the score.</p></div>")
    e2.html("<div class='card accent' style='--accent:var(--grad)'><h4><span class='ic' style='background:#ECFEFF'>🔍</span>"
            "Explainable</h4><p class='muted'>Every score comes with the matched, missing and related skills that "
            "produced it.</p></div>")
    e3.html("<div class='card accent' style='--accent:var(--grad)'><h4><span class='ic' style='background:#FDF2F8'>🧑‍💼</span>"
            "Human in the loop</h4><p class='muted'>The tool supports a recruiter. It never makes a hiring decision "
            "on its own.</p></div>")


# --------------------------------------------------------------------------- main
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    config = sidebar_config()
    config_json = json.dumps(asdict(config), sort_keys=True)
    engine = get_engine(config_json)
    if config.use_sbert and engine.semantic_method != "sbert":
        st.sidebar.warning("Sentence-BERT is not available, so semantic scoring is off. "
                           "Install `sentence-transformers` and check the internet connection.")
    sidebar_footer()

    hero(len(engine.taxonomy.skills))
    tab1, tab2, tab3, tab4 = st.tabs([":material/target: Match one resume", ":material/leaderboard: Rank candidates",
                                      ":material/label: Skill extractor", ":material/info: How it works"])
    with tab1:
        page_single(engine, config, config_json)
    with tab2:
        page_rank(engine, config, config_json)
    with tab3:
        page_extract(engine)
    with tab4:
        page_about()


main()
