"""0-100 fit score, keyword report and multi-resume ranking."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .models import EmbeddingEncoder, TfidfEncoder
from .skills import SkillGap, skill_gap

# weight of semantic similarity vs. skill coverage in the final score
SEMANTIC_WEIGHT = 0.6


def calibrate(cos: float, lo: float, hi: float) -> float:
    """Map a raw cosine onto 0-1 using the encoder's typical range."""
    return float(np.clip((cos - lo) / (hi - lo), 0.0, 1.0))


@dataclass
class MatchReport:
    score: int                       # 0-100
    semantic: float                  # calibrated similarity, 0-1
    raw_cosine: float
    skill_coverage: float | None     # 0-1, None if JD lists no known skills
    top_keywords: list[tuple[str, float]] = field(default_factory=list)
    gap: SkillGap = field(default_factory=SkillGap)
    method: str = "tfidf"

    def to_dict(self) -> dict:
        return {
            "score": self.score,
            "method": self.method,
            "semantic": round(self.semantic, 3),
            "raw_cosine": round(self.raw_cosine, 3),
            "skill_coverage": None if self.skill_coverage is None else round(self.skill_coverage, 3),
            "top_keywords": [k for k, _ in self.top_keywords],
            "matched_skills": self.gap.matched,
            "missing_skills": self.gap.missing,
        }


def combine(semantic: float, coverage: float | None, w: float = SEMANTIC_WEIGHT) -> int:
    if coverage is None:
        return round(100 * semantic)
    return round(100 * (w * semantic + (1 - w) * coverage))


class Matcher:
    """Scores resume/JD pairs.

    ``tfidf`` is fitted on the pair itself plus an optional background corpus
    (better IDF estimates). ``minilm`` needs no fitting. Top keywords always
    come from TF-IDF because embeddings aren't interpretable per term."""

    def __init__(self, method: str = "tfidf", background: list[str] | None = None,
                 embedder: EmbeddingEncoder | None = None):
        self.method = method
        self.background = background or []
        self.embedder = embedder
        if method == "minilm" and self.embedder is None:
            self.embedder = EmbeddingEncoder()

    def _tfidf(self, docs: list[str]) -> TfidfEncoder:
        return TfidfEncoder(max_df=1.0 if len(docs) + len(self.background) < 10 else 0.9).fit(
            self.background + docs)

    def _keywords(self, resume: str, jd: str, k: int = 15) -> list[tuple[str, float]]:
        # unlemmatized text reads better in a report ("managing" not "manage")
        kw = TfidfEncoder(lemmatize_text=False, stop_words="english", max_df=1.0)
        kw.fit(self.background + [resume, jd])
        return kw.top_shared_terms(resume, jd, k=k)

    def match(self, resume: str, jd: str) -> MatchReport:
        tf = self._tfidf([resume, jd])
        keywords = self._keywords(resume, jd)
        if self.method == "minilm":
            E = self.embedder.transform([resume, jd])
            cos = float(self.embedder.similarity(E[:1], E[1:])[0, 0])
            lo, hi = self.embedder.calib
        else:
            X = tf.transform([resume, jd])
            cos = float(tf.similarity(X[0], X[1])[0, 0])
            lo, hi = tf.calib
        sem = calibrate(cos, lo, hi)
        gap = skill_gap(resume, jd)
        cov = gap.coverage
        return MatchReport(score=combine(sem, cov), semantic=sem, raw_cosine=cos,
                           skill_coverage=cov, top_keywords=keywords, gap=gap, method=self.method)

    def rank(self, resumes: dict[str, str], jd: str) -> pd.DataFrame:
        """Rank several resumes against one JD. Returns a DataFrame sorted by
        score with per-resume coverage and missing skills."""
        names, texts = list(resumes), list(resumes.values())
        if self.method == "minilm":
            E = self.embedder.transform(texts + [jd])
            cos = self.embedder.similarity(E[:-1], E[-1:]).ravel()
            lo, hi = self.embedder.calib
        else:
            tf = self._tfidf(texts + [jd])
            X = tf.transform(texts + [jd])
            cos = tf.similarity(X[:-1], X[-1]).ravel()
            lo, hi = tf.calib
        rows = []
        for name, text, c in zip(names, texts, cos):
            gap = skill_gap(text, jd)
            sem = calibrate(float(c), lo, hi)
            rows.append({
                "resume": name,
                "score": combine(sem, gap.coverage),
                "similarity": round(float(c), 3),
                "skill_coverage": None if gap.coverage is None else round(gap.coverage, 2),
                "matched_skills": ", ".join(gap.matched),
                "missing_skills": ", ".join(gap.missing),
            })
        df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
        df.index.name = "rank"
        return df
