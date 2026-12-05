"""Streamlit app: score one resume against a job description, or rank many.

    streamlit run app.py
"""
from __future__ import annotations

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


# --------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def get_matcher(method: str) -> Matcher:
    return Matcher(method=method)


def read_upload(f) -> str:
    name = f.name.lower()
    data = f.read()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    if name.endswith(".docx"):
        from docx import Document
        return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)
    return data.decode("utf-8", errors="ignore")


def score_color(s: int) -> str:
    return "green" if s >= 70 else "orange" if s >= 45 else "red"


# --------------------------------------------------------------------------
st.title("Resume-to-Job Matcher")
st.caption("Scores resume–job description fit on a 0–100 scale, lists the top matching "
           "keywords and the skills the resume is missing.")

with st.sidebar:
    st.header("Settings")
    label = st.radio("Similarity model",
                     ["Sentence embeddings (all-MiniLM-L6-v2)", "TF-IDF + cosine (baseline)"])
    method = "minilm" if label.startswith("Sentence") else "tfidf"
    st.markdown(
        "**How the score works**  \n"
        "60% semantic similarity (cosine, rescaled to 0–1) + 40% skill coverage "
        "(share of the job's skills found in the resume, weighted by how often the job mentions them)."
    )

try:
    matcher = get_matcher(method)
    if method == "minilm":
        matcher.embedder.model  # force load so failures surface here
except Exception as e:  # noqa: BLE001
    st.warning(f"Couldn't load the embedding model ({e}). Falling back to TF-IDF.")
    method, matcher = "tfidf", get_matcher("tfidf")

tab_one, tab_rank = st.tabs(["Match one resume", "Rank several resumes"])

# ---- single match --------------------------------------------------------
with tab_one:
    c1, c2 = st.columns(2)
    with c1:
        up = st.file_uploader("Resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"], key="r_up")
        resume = st.text_area("…or paste resume text", read_upload(up) if up else SAMPLE_RESUME,
                              height=260, key="r_txt")
    with c2:
        jd = st.text_area("Job description", SAMPLE_JD, height=330, key="jd_one")

    if st.button("Score match", type="primary", disabled=not (resume.strip() and jd.strip())):
        with st.spinner("Scoring…"):
            rep = matcher.match(resume, jd)

        m1, m2, m3 = st.columns(3)
        m1.metric("Fit score", f"{rep.score} / 100")
        m2.metric("Semantic similarity", f"{rep.semantic:.0%}", help=f"raw cosine {rep.raw_cosine:.3f}")
        m3.metric("Skill coverage", "n/a" if rep.skill_coverage is None else f"{rep.skill_coverage:.0%}")
        st.progress(rep.score / 100)
        st.markdown(f"**Verdict:** :{score_color(rep.score)}["
                    f"{'Strong' if rep.score >= 70 else 'Partial' if rep.score >= 45 else 'Weak'} match]")

        k1, k2 = st.columns(2)
        with k1:
            st.subheader("Missing skills")
            if rep.gap.missing:
                st.markdown(" ".join(f":red-background[{s}]" for s in rep.gap.missing))
            else:
                st.success("The resume covers every skill the job lists.")
            st.subheader("Matched skills")
            st.markdown(" ".join(f":green-background[{s}]" for s in rep.gap.matched) or "_none_")
        with k2:
            st.subheader("Top matching keywords")
            if rep.top_keywords:
                kw = pd.DataFrame(rep.top_keywords, columns=["keyword", "weight"])
                st.bar_chart(kw.set_index("keyword"), horizontal=True)
            else:
                st.info("No shared keywords.")

        st.subheader("Skill-gap report")
        rows = [{"skill": s, "mentions in JD": n, "in resume": s in rep.gap.matched,
                 "mentions in resume": rep.gap.matched.get(s, 0)}
                for s, n in sorted(rep.gap.jd_skills.items(), key=lambda x: -x[1])]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if rep.gap.extra:
            st.caption("Other skills on the resume: " + ", ".join(rep.gap.extra))
        st.download_button("Download report (JSON)", pd.Series(rep.to_dict()).to_json(indent=2),
                           "match_report.json", "application/json")

# ---- ranking -------------------------------------------------------------
with tab_rank:
    jd_r = st.text_area("Job description", SAMPLE_JD, height=200, key="jd_rank")
    files = st.file_uploader("Upload resumes", type=["pdf", "docx", "txt"],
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
