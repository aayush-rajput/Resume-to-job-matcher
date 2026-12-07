"""Streamlit app: score one resume against a job description, or rank many.

    streamlit run app.py
"""
from __future__ import annotations

import html
import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rjm.scoring import Matcher  # noqa: E402

st.set_page_config(page_title="Resume-to-Job Matcher", page_icon="📄", layout="wide")

SAMPLE_JD = """Data Scientist
We're looking for a data scientist to build machine learning models for demand forecasting.
Requirements: Python, SQL, pandas, scikit-learn, statistics, A/B testing.
Experience with deep learning (PyTorch or TensorFlow), Spark and AWS is a plus.
Strong communication skills and experience with Tableau or Power BI."""

SAMPLE_RESUME = """Analyst with 3 years of experience in Python, pandas and SQL.
Built churn prediction models with scikit-learn and presented results in Tableau dashboards.
Ran A/B tests for pricing changes. B.Tech in Computer Science."""

ACCENT, INK, MUTED = "#D9480F", "#0F1720", "#4B5563"

st.markdown(f"""
<style>
.block-container {{max-width: 1180px; padding-top: 2.2rem;}}
h1, h2, h3 {{letter-spacing: -0.02em; color: {INK};}}
.hero {{margin-bottom: 1.2rem;}}
.hero .eyebrow {{font: 500 12px monospace; letter-spacing: .08em; text-transform: uppercase; color: {MUTED};}}
.hero h1 {{margin: .2rem 0 .3rem; font-size: 2.4rem; line-height: 1.05;}}
.hero p {{margin: 0; color: #374151; max-width: 640px;}}
.card {{background: #fff; border: 1px solid #D9DEE5; border-radius: 14px; padding: 22px 24px;}}
.score {{display: flex; align-items: flex-end; gap: 14px; flex-wrap: wrap;}}
.score .num {{font-size: 5rem; font-weight: 800; line-height: .9; letter-spacing: -0.03em;}}
.score .of {{color: {MUTED}; padding-bottom: 8px;}}
.pill {{display: inline-block; padding: 3px 12px; border-radius: 99px; font-weight: 600; font-size: 13px;}}
.bar {{display: flex; align-items: center; gap: 12px; margin-top: 10px; font-size: 14px;}}
.bar .lab {{width: 140px; color: #374151;}}
.bar .trk {{flex: 1; height: 8px; background: #E5E8ED; border-radius: 99px; overflow: hidden;}}
.bar .fil {{height: 100%; background: {INK};}}
.bar .val {{width: 44px; text-align: right; font-family: monospace;}}
.chips {{display: flex; flex-wrap: wrap; gap: 6px;}}
.chip {{font: 13px monospace; padding: 4px 10px; border-radius: 6px;}}
.chip.good {{background: #DDF3E8; color: #0B5C3A;}}
.chip.bad {{background: #FBE4DC; color: #8A2A0A;}}
.sec {{font-weight: 600; margin: 0 0 10px;}}
.stButton > button[kind="primary"] {{padding: .6rem 1.6rem; font-weight: 600;}}
</style>
<div class="hero">
  <div class="eyebrow">NLP ranking system</div>
  <h1>Resume-to-Job Matcher</h1>
  <p>Score resume–job fit on a 0–100 scale, see the keywords that match and the skills your resume is missing, or rank several resumes for one job.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def get_matcher(method: str) -> Matcher:
    m = Matcher(method=method)
    if method == "minilm":
        m.embedder.model  # load now so a failure surfaces here, not mid-scoring
    return m


def read_upload(f) -> str:
    name, data = f.name.lower(), f.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def chips(items, kind: str) -> str:
    if not items:
        return f'<span style="color:{MUTED}">None</span>'
    return '<div class="chips">' + "".join(
        f'<span class="chip {kind}">{html.escape(str(s))}</span>' for s in items) + "</div>"


def verdict(score: int):
    if score >= 70:
        return "Strong match", "#DDF3E8", "#0B5C3A", "#0F7B4F"
    if score >= 45:
        return "Partial match", "#FDF1D8", "#7A4B00", ACCENT
    return "Weak match", "#FBE4DC", "#8A2A0A", ACCENT


def bar(label: str, frac: float | None) -> str:
    pct = 0 if frac is None else round(100 * frac)
    val = "n/a" if frac is None else f"{pct}%"
    return (f'<div class="bar"><span class="lab">{label}</span><span class="trk">'
            f'<span class="fil" style="display:block;width:{pct}%"></span></span>'
            f'<span class="val">{val}</span></div>')


# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    label = st.radio("Similarity model",
                     ["TF-IDF + cosine (baseline)", "Sentence embeddings (all-MiniLM-L6-v2)"],
                     help="In our cross-validated evaluation TF-IDF scored higher (86.5% vs 72.1% top-1).")
    method = "tfidf" if label.startswith("TF-IDF") else "minilm"
    st.markdown("**How the score works**")
    st.caption("100 × (0.6 × semantic similarity + 0.4 × skill coverage). Skill coverage is the "
               "share of the job's skills found in the resume, weighted by how often the posting "
               "repeats each one.")
    st.caption("Scores are decision support, not a hiring verdict.")

try:
    matcher = get_matcher(method)
except Exception as e:  # noqa: BLE001
    st.warning(f"Couldn't load the embedding model ({e}). Using TF-IDF instead.")
    method, matcher = "tfidf", get_matcher("tfidf")

tab_one, tab_rank = st.tabs(["Match one resume", "Rank several resumes"])

# ---- single match --------------------------------------------------------
with tab_one:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Resume")
        up = st.file_uploader("Upload PDF, DOCX or TXT", type=["pdf", "docx", "txt"], key="r_up")
        resume = st.text_area("Or paste the text", read_upload(up) if up else SAMPLE_RESUME,
                              height=250, key="r_txt")
    with c2:
        st.markdown("##### Job description")
        jd = st.text_area("Paste the full posting", SAMPLE_JD, height=360, key="jd_one")

    go = st.button("Score match", type="primary", disabled=not (resume.strip() and jd.strip()))
    if go:
        with st.spinner("Scoring…"):
            rep = matcher.match(resume, jd)
        name, bg, fg, color = verdict(rep.score)

        left, right = st.columns([1, 1], gap="large")
        with left:
            st.markdown(
                f'<div class="card"><div class="score"><span class="num" style="color:{color}">'
                f'{rep.score}</span><span class="of">out of 100</span></div>'
                f'<div style="margin:10px 0 4px"><span class="pill" style="background:{bg};color:{fg}">{name}</span></div>'
                f'{bar("Semantic similarity", rep.semantic)}{bar("Skill coverage", rep.skill_coverage)}</div>',
                unsafe_allow_html=True)
        with right:
            st.markdown(
                f'<div class="card"><p class="sec">Missing from the resume ({len(rep.gap.missing)})</p>'
                f'{chips(rep.gap.missing, "bad")}'
                f'<p class="sec" style="margin-top:18px">Matched skills ({len(rep.gap.matched)})</p>'
                f'{chips(rep.gap.matched, "good")}</div>', unsafe_allow_html=True)

        k1, k2 = st.columns(2, gap="large")
        with k1:
            st.markdown("##### Top matching keywords")
            if rep.top_keywords:
                kw = pd.DataFrame(rep.top_keywords, columns=["keyword", "weight"])
                st.bar_chart(kw.set_index("keyword"), horizontal=True, color=ACCENT)
            else:
                st.info("No shared keywords.")
        with k2:
            st.markdown("##### Skill-gap report")
            rows = [{"skill": s, "in job": n, "in resume": rep.gap.matched.get(s, 0)}
                    for s, n in sorted(rep.gap.jd_skills.items(), key=lambda x: -x[1])]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            else:
                st.info("No known skills found in the job description.")
            if rep.gap.extra:
                st.caption("Other skills on the resume: " + ", ".join(rep.gap.extra))
        st.download_button("Download report (JSON)", pd.Series(rep.to_dict()).to_json(indent=2),
                           "match_report.json", "application/json")

# ---- ranking -------------------------------------------------------------
with tab_rank:
    st.markdown("##### Job description")
    jd_r = st.text_area("Paste the posting to rank against", SAMPLE_JD, height=180, key="jd_rank")
    files = st.file_uploader("Upload resumes (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True, key="rank_up")
    if st.button("Rank resumes", type="primary", disabled=not (files and jd_r.strip())):
        resumes = {f.name: read_upload(f) for f in files}
        empty = [n for n, t in resumes.items() if not t.strip()]
        resumes = {n: t for n, t in resumes.items() if t.strip()}
        if empty:
            st.warning("No text could be read from: " + ", ".join(empty) + " (scanned PDFs need OCR).")
        if resumes:
            with st.spinner(f"Ranking {len(resumes)} resumes…"):
                table = matcher.rank(resumes, jd_r)
            st.dataframe(table, width="stretch",
                         column_config={"score": st.column_config.ProgressColumn(
                             "score", min_value=0, max_value=100, format="%d")})
            st.download_button("Download ranking (CSV)", table.to_csv(), "ranking.csv", "text/csv")
