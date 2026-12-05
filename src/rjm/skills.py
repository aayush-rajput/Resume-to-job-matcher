"""Skill extraction with spaCy's PhraseMatcher and skill-gap reports."""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DEFAULT_SKILLS_FILE = Path(__file__).resolve().parents[2] / "data" / "skills.txt"


def load_skill_vocab(path: str | Path = DEFAULT_SKILLS_FILE) -> dict[str, list[str]]:
    """Read ``skills.txt``: one skill per line, aliases separated by ``|``.
    The first name on a line is the canonical name. ``#`` starts a comment."""
    vocab: dict[str, list[str]] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        names = [n.strip() for n in line.split("|") if n.strip()]
        vocab[names[0]] = names
    return vocab


class SkillExtractor:
    """Case-insensitive phrase matching over a skill vocabulary.

    Uses a blank spaCy tokenizer so matching works with or without a
    trained pipeline; the tokenizer handles tokens like "c++", "node.js"
    and multi-word skills ("machine learning")."""

    def __init__(self, skills_file: str | Path = DEFAULT_SKILLS_FILE):
        import spacy
        from spacy.matcher import PhraseMatcher

        self.vocab = load_skill_vocab(skills_file)
        self.nlp = spacy.blank("en")
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        for canonical, aliases in self.vocab.items():
            self.matcher.add(canonical, [self.nlp.make_doc(a) for a in aliases])

    def extract(self, text: str) -> dict[str, int]:
        """Return {canonical skill: mention count}."""
        if not text:
            return {}
        doc = self.nlp.make_doc(text)
        from spacy.tokens import Span
        from spacy.util import filter_spans

        # keep longest non-overlapping spans ("machine learning" beats "learning")
        spans = [Span(doc, s, e, label=m) for m, s, e in self.matcher(doc)]
        counts: dict[str, int] = {}
        for span in filter_spans(spans):
            counts[span.label_] = counts.get(span.label_, 0) + 1
        return counts


@lru_cache(maxsize=1)
def default_extractor() -> SkillExtractor:
    return SkillExtractor()


@dataclass
class SkillGap:
    matched: dict[str, int] = field(default_factory=dict)   # skill -> mentions in resume
    missing: list[str] = field(default_factory=list)        # in JD, not in resume
    extra: list[str] = field(default_factory=list)          # in resume, not in JD
    jd_skills: dict[str, int] = field(default_factory=dict)

    @property
    def coverage(self) -> float | None:
        """Share of the JD's skills that appear in the resume, weighted by how
        often the JD mentions each. ``None`` when the JD names no known skill."""
        total = sum(self.jd_skills.values())
        if not total:
            return None
        hit = sum(n for s, n in self.jd_skills.items() if s in self.matched)
        return hit / total


def skill_gap(resume: str, jd: str, extractor: SkillExtractor | None = None) -> SkillGap:
    ex = extractor or default_extractor()
    r, j = ex.extract(resume), ex.extract(jd)
    matched = {s: r[s] for s in j if s in r}
    missing = sorted((s for s in j if s not in r), key=lambda s: (-j[s], s))
    extra = sorted(s for s in r if s not in j)
    return SkillGap(matched=matched, missing=missing, extra=extra, jd_skills=j)
