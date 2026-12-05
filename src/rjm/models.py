"""Text encoders: TF-IDF baseline and sentence-transformer embeddings.

Both expose the same interface so evaluation and scoring don't care which
one they get:

    enc.fit(corpus)              # TF-IDF learns vocab/IDF; embeddings no-op
    X = enc.transform(texts)     # L2-normalised vectors (sparse or dense)
    sims = enc.similarity(A, B)  # cosine similarity matrix
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .preprocess import clean_text, lemmatize, text_hash

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_DIR = Path(os.environ.get("RJM_CACHE", Path(__file__).resolve().parents[2] / ".cache"))


class TfidfEncoder:
    name = "tfidf"
    # cosine range used to map raw similarity onto 0-1 for the 0-100 score;
    # TF-IDF cosines between a resume and a JD rarely exceed ~0.5
    calib = (0.02, 0.45)

    def __init__(self, ngram_range=(1, 2), min_df=1, max_df=0.9,
                 max_features=50_000, sublinear_tf=True, lemmatize_text=True, stop_words=None):
        self.lemmatize_text = lemmatize_text
        self.vec = TfidfVectorizer(
            ngram_range=ngram_range, min_df=min_df, max_df=max_df,
            max_features=max_features, sublinear_tf=sublinear_tf, stop_words=stop_words,
            token_pattern=r"(?u)\b[\w+#.]*\w[\w+#]*\b",
        )
        self._fitted = False

    def _prep(self, texts):
        texts = list(texts)
        return lemmatize(texts) if self.lemmatize_text else [clean_text(t) for t in texts]

    def fit(self, corpus):
        self.vec.fit(self._prep(corpus))
        self._fitted = True
        return self

    def transform(self, texts):
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        return self.vec.transform(self._prep(texts))  # already L2-normalised

    def fit_transform(self, corpus):
        X = self.vec.fit_transform(self._prep(corpus))
        self._fitted = True
        return X

    @staticmethod
    def similarity(A, B) -> np.ndarray:
        S = A @ B.T
        return S.toarray() if sparse.issparse(S) else np.asarray(S)

    def top_shared_terms(self, a_text: str, b_text: str, k: int = 15) -> list[tuple[str, float]]:
        """Terms that contribute most to the cosine between two documents
        (product of their TF-IDF weights)."""
        A, B = self.transform([a_text, b_text])
        contrib = A.multiply(B).toarray().ravel()
        idx = np.argsort(contrib)[::-1][:k]
        vocab = self.vec.get_feature_names_out()
        return [(vocab[i], float(contrib[i])) for i in idx if contrib[i] > 0]


class EmbeddingEncoder:
    """Sentence-transformer embeddings (default: all-MiniLM-L6-v2).

    MiniLM truncates input at 256 word pieces, but resumes are often 500+
    words. Each text is split into overlapping word windows, every window
    is embedded, and the window vectors are mean-pooled and re-normalised,
    so the whole resume counts rather than only its first paragraph."""

    name = "minilm"
    # MiniLM cosines for related docs sit roughly in 0.2-0.8
    calib = (0.15, 0.80)

    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL, chunk_words: int = 180,
                 overlap: int = 30, batch_size: int = 32, cache: bool = True, model=None):
        self.model_name = model_name
        self.chunk_words = chunk_words
        self.overlap = overlap
        self.batch_size = batch_size
        self.cache = cache
        self._model = model  # allows injecting a model (tests, custom loaders)

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, corpus):
        return self  # nothing to learn

    def _chunks(self, text: str) -> list[str]:
        words = clean_text(text).split()
        if not words:
            return [""]
        step = max(1, self.chunk_words - self.overlap)
        return [" ".join(words[i:i + self.chunk_words])
                for i in range(0, max(1, len(words) - self.overlap), step)]

    def transform(self, texts) -> np.ndarray:
        texts = list(texts)
        cache_file = None
        if self.cache and len(texts) > 20:
            key = text_hash([self.model_name, str(self.chunk_words), str(self.overlap), *texts])
            cache_file = CACHE_DIR / f"emb_{key}.npy"
            if cache_file.exists():
                return np.load(cache_file)

        chunks, owner = [], []
        for i, t in enumerate(texts):
            for c in self._chunks(t):
                chunks.append(c)
                owner.append(i)
        E = np.asarray(self.model.encode(chunks, batch_size=self.batch_size,
                                         normalize_embeddings=True, show_progress_bar=False))
        owner = np.asarray(owner)
        out = np.zeros((len(texts), E.shape[1]), dtype=np.float32)
        np.add.at(out, owner, E)
        out = normalize(out)

        if cache_file is not None:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, out)
        return out

    def fit_transform(self, corpus):
        return self.transform(corpus)

    @staticmethod
    def similarity(A, B) -> np.ndarray:
        return np.asarray(A) @ np.asarray(B).T


def get_encoder(name: str, **kw):
    name = name.lower()
    if name in ("tfidf", "tf-idf", "baseline"):
        return TfidfEncoder(**kw)
    if name in ("minilm", "embedding", "embeddings", "sbert"):
        return EmbeddingEncoder(**kw)
    raise ValueError(f"Unknown encoder {name!r}; use 'tfidf' or 'minilm'.")
