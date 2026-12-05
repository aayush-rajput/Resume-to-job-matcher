"""Text cleaning, lemmatization and dataset loading/deduplication."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import pandas as pd

_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+")
_PHONE = re.compile(r"\+?\d[\d\s\-()]{7,}\d")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")
# keep + # . so "c++", "c#", "node.js" survive
_PUNCT = re.compile(r"[^a-z0-9+#.\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Light normalisation shared by every model: lowercase, strip URLs,
    emails, phone numbers, non-ASCII and punctuation."""
    if not isinstance(text, str):
        return ""
    t = text.replace("\\r", " ").replace("\\n", " ")
    t = _URL.sub(" ", t)
    t = _EMAIL.sub(" ", t)
    t = _PHONE.sub(" ", t)
    t = _NON_ASCII.sub(" ", t).lower()
    t = _PUNCT.sub(" ", t)
    # drop dots that are sentence punctuation, keep those inside tokens
    t = re.sub(r"(?<![a-z0-9])\.|\.(?![a-z0-9])", " ", t)
    return _SPACES.sub(" ", t).strip()


@lru_cache(maxsize=1)
def get_nlp():
    """Load spaCy for lemmatization. Falls back to a blank English pipeline
    (tokenizer + stopwords only) if en_core_web_sm isn't installed."""
    import spacy

    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError:
        return spacy.blank("en")


@lru_cache(maxsize=1)
def _protected_tokens() -> frozenset[str]:
    """Skill names/aliases the lemmatizer must not touch ("aws" -> "aw",
    "pandas" -> "panda")."""
    from .skills import DEFAULT_SKILLS_FILE, load_skill_vocab

    try:
        vocab = load_skill_vocab(DEFAULT_SKILLS_FILE)
    except OSError:
        return frozenset()
    return frozenset(w.lower() for names in vocab.values() for n in names for w in n.split())


def lemmatize(texts: Iterable[str], batch_size: int = 64) -> list[str]:
    """Clean, remove stopwords and lemmatize. Used for the TF-IDF baseline;
    sentence embeddings get the lightly cleaned text instead, since
    transformers do better with natural word forms."""
    nlp = get_nlp()
    has_lemmas = "lemmatizer" in nlp.pipe_names
    keep = _protected_tokens()
    cleaned = [clean_text(t) for t in texts]
    out = []
    for doc in nlp.pipe(cleaned, batch_size=batch_size):
        toks = []
        for tok in doc:
            if tok.is_stop or tok.is_space or len(tok.text) < 2:
                continue
            if tok.like_num and not any(c.isalpha() for c in tok.text):
                continue
            use_lemma = has_lemmas and tok.text not in keep
            toks.append(tok.lemma_ if use_lemma else tok.text)
        out.append(" ".join(toks))
    return out


# --------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------
_TEXT_COLS = ("resume", "resume_str", "text", "resume_text")
_LABEL_COLS = ("category", "label", "job_category")


def load_resume_dataset(path: str | Path) -> pd.DataFrame:
    """Load a labelled resume CSV and return columns ``text`` and ``category``.

    Works with the common Kaggle layouts:
    * UpdatedResumeDataSet.csv  -> Category, Resume
    * Resume.csv (livecareer)   -> ID, Resume_str, Resume_html, Category
    """
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    text_col = next((cols[c] for c in _TEXT_COLS if c in cols), None)
    label_col = next((cols[c] for c in _LABEL_COLS if c in cols), None)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Couldn't find text/label columns in {list(df.columns)}. "
            f"Expected one of {_TEXT_COLS} and one of {_LABEL_COLS}."
        )
    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "category"})
    df["category"] = df["category"].astype(str).str.strip()
    return df


def deduplicate(df: pd.DataFrame, text_col: str = "text") -> tuple[pd.DataFrame, int]:
    """Drop empty and duplicate resumes. Duplicates are detected on the
    cleaned text so whitespace/case variants collapse too. Returns the
    deduplicated frame and the number of rows removed.

    This matters: the popular Kaggle resume set has 962 rows but far fewer
    unique resumes, and leaving duplicates in lets the same resume land in
    both train and test, which inflates every metric."""
    before = len(df)
    key = df[text_col].map(clean_text)
    df = df.assign(_key=key)
    df = df[df["_key"].str.len() > 0]
    df = df.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    return df, before - len(df)


def text_hash(texts: Iterable[str]) -> str:
    h = hashlib.sha1()
    for t in texts:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]
