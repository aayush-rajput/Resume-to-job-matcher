import numpy as np
import pandas as pd
import pytest

from rjm import evaluate as ev
from rjm.models import EmbeddingEncoder, TfidfEncoder
from rjm.preprocess import clean_text, deduplicate, lemmatize
from rjm.scoring import Matcher, calibrate, combine
from rjm.skills import skill_gap

RESUME = ("Data analyst. Python, pandas, scikit-learn, machine learning, SQL, Tableau. "
          "Ran A/B tests. Deployed models on AWS with Docker.")
JD = ("Data scientist with Python, SQL, machine learning, deep learning, PyTorch, Spark and AWS. "
      "Strong statistics and A/B testing.")


class FakeModel:
    """Stands in for SentenceTransformer: bag-of-hashed-words vectors."""
    dim = 64

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.split():
                out[i, hash(w) % self.dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def test_clean_text_keeps_tech_tokens():
    t = clean_text("Email me@x.com! Skills: C++, C#, Node.js; visit https://a.b")
    assert "c++" in t and "c#" in t and "node.js" in t
    assert "@" not in t and "https" not in t


def test_lemmatize_removes_stopwords_and_protects_skills():
    out = lemmatize(["I was managing the AWS pandas pipelines"])[0].split()
    assert "the" not in out and "was" not in out
    assert "aws" in out and "pandas" in out  # not "aw" / "panda"


def test_deduplicate_collapses_case_and_whitespace():
    df = pd.DataFrame({"text": ["Python dev", "python   DEV", "Java dev", ""], "category": list("aabc")})
    out, removed = deduplicate(df)
    assert len(out) == 2 and removed == 2


def test_skill_gap():
    g = skill_gap(RESUME, JD)
    assert {"Python", "SQL", "Machine Learning", "AWS", "A/B Testing"} <= set(g.matched)
    assert {"PyTorch", "Spark", "Deep Learning"} <= set(g.missing)
    assert 0 < g.coverage < 1


def test_multiword_skill_wins_over_parts():
    g = skill_gap("experience in machine learning", "machine learning")
    assert g.matched == {"Machine Learning": 1}


def test_score_bounds():
    assert calibrate(-1, 0.1, 0.8) == 0 and calibrate(2, 0.1, 0.8) == 1
    assert combine(1.0, 1.0) == 100 and combine(0.0, None) == 0


def test_match_report_tfidf():
    rep = Matcher("tfidf").match(RESUME, JD)
    assert 0 <= rep.score <= 100
    kws = [k for k, _ in rep.top_keywords]
    assert "python" in kws and "sql" in kws
    assert "PyTorch" in rep.gap.missing


def test_better_resume_scores_higher():
    m = Matcher("tfidf")
    weak = "Sales executive. Negotiation, CRM, lead generation, B2B accounts."
    assert m.match(RESUME, JD).score > m.match(weak, JD).score


def test_embedding_encoder_chunks_and_pools():
    enc = EmbeddingEncoder(model=FakeModel(), chunk_words=10, overlap=2, cache=False)
    long_text = " ".join(f"word{i}" for i in range(55))
    assert len(enc._chunks(long_text)) > 1
    X = enc.transform([long_text, "short text"])
    assert X.shape == (2, FakeModel.dim)
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-5)


def test_rank_orders_resumes():
    m = Matcher("minilm", embedder=EmbeddingEncoder(model=FakeModel(), cache=False))
    table = m.rank({"good": RESUME, "bad": "Chef. Cooking and baking."}, JD)
    assert table.iloc[0]["resume"] == "good"


@pytest.fixture(scope="module")
def sample_df():
    import random
    rng = random.Random(0)
    vocab = {"data": "python pandas sql statistics machine learning",
             "web": "html css javascript react figma",
             "ops": "docker kubernetes terraform aws linux",
             "hr": "recruitment onboarding payroll employee relations"}
    rows = []
    for cat, words in vocab.items():
        w = words.split()
        for _ in range(15):
            rows.append({"Category": cat, "Resume": " ".join(rng.sample(w, 3)) + f" id{rng.random()}"})
    return pd.DataFrame(rows).rename(columns={"Resume": "text", "Category": "category"})


def test_evaluation_both_methods(sample_df):
    results, info = ev.run(sample_df, methods=["tfidf", "minilm"], ks=(1, 3),
                           encoders={"minilm": EmbeddingEncoder(model=FakeModel(), cache=False)})
    assert set(results) == {"tfidf", "minilm"} and not info["errors"]
    r = results["tfidf"]
    assert r.topk[1] <= r.topk[3] <= 1
    assert 0 <= r.macro_f1 <= 1
    assert r.confusion.values.sum() == info["n_test"]
    table = ev.comparison_table(results)
    assert {"top1_acc", "top3_acc", "macro_f1"} <= set(table.columns)


def test_failed_method_is_skipped_not_fatal(sample_df):
    class Broken:
        def fit_transform(self, _):
            raise RuntimeError("no model")
    results, info = ev.run(sample_df, methods=["tfidf", "minilm"], encoders={"minilm": Broken()})
    assert "tfidf" in results and "minilm" in info["errors"]
