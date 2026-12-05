"""Evaluate TF-IDF vs. sentence-embedding matching on a labelled resume set.

Task: given a resume, rank job categories by fit. Each category's profile is
the mean (centroid) of its *training* resumes' vectors; held-out test
resumes are ranked against those profiles by cosine similarity.

Metrics
* top-k accuracy: true category is among the k highest-ranked
* macro / weighted F1 and accuracy of the top-1 prediction
* per-category precision/recall/F1, confusion matrix and the most
  frequently confused category pairs

Usage
    python -m rjm.evaluate --data data/UpdatedResumeDataSet.csv
    python -m rjm.evaluate --data data/resumes.csv --methods tfidf --out results
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize

from .models import get_encoder
from .preprocess import deduplicate, load_resume_dataset


@dataclass
class EvalResult:
    method: str
    topk: dict[int, float]
    accuracy: float
    macro_f1: float
    weighted_f1: float
    per_class: pd.DataFrame
    confusion: pd.DataFrame
    misclassified: pd.DataFrame
    confused_pairs: pd.DataFrame
    seconds: float
    meta: dict = field(default_factory=dict)

    def summary(self) -> dict:
        d = {"method": self.method, "accuracy": round(self.accuracy, 4),
             "macro_f1": round(self.macro_f1, 4), "weighted_f1": round(self.weighted_f1, 4),
             "seconds": round(self.seconds, 1)}
        d.update({f"top{k}_acc": round(v, 4) for k, v in self.topk.items()})
        return d


def prepare(df: pd.DataFrame, min_per_class: int = 3) -> tuple[pd.DataFrame, dict]:
    """Deduplicate and drop categories too small to split."""
    n0 = len(df)
    df, n_dupes = deduplicate(df)
    counts = df["category"].value_counts()
    small = counts[counts < min_per_class].index.tolist()
    df = df[~df["category"].isin(small)].reset_index(drop=True)
    info = {"rows_raw": n0, "duplicates_removed": n_dupes, "dropped_categories": small,
            "rows_used": len(df), "n_categories": df["category"].nunique()}
    return df, info


def split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    return train_test_split(df, test_size=test_size, random_state=seed,
                            stratify=df["category"])


def centroids(X, labels: np.ndarray, classes: list[str]):
    rows = []
    for c in classes:
        m = X[labels == c].mean(axis=0)
        rows.append(np.asarray(m).ravel())
    return normalize(np.vstack(rows))


def evaluate_method(method: str, train: pd.DataFrame, test: pd.DataFrame,
                    ks=(1, 3, 5), encoder=None) -> EvalResult:
    t0 = time.time()
    enc = encoder or get_encoder(method)
    Xtr = enc.fit_transform(train["text"].tolist())
    Xte = enc.transform(test["text"].tolist())
    if sparse.issparse(Xtr):
        Xtr, Xte = Xtr.tocsr(), Xte.tocsr()

    classes = sorted(train["category"].unique())
    C = centroids(Xtr, train["category"].to_numpy(), classes)
    S = np.asarray(Xte @ C.T) if not sparse.issparse(Xte) else (Xte @ C.T)
    S = np.asarray(S)
    order = np.argsort(-S, axis=1)
    ranked = np.array(classes)[order]

    y = test["category"].to_numpy()
    y_pred = ranked[:, 0]
    topk = {k: float(np.mean([y[i] in ranked[i, :k] for i in range(len(y))]))
            for k in ks if k <= len(classes)}

    report = classification_report(y, y_pred, labels=classes, output_dict=True, zero_division=0)
    per_class = (pd.DataFrame(report).T.loc[classes, ["precision", "recall", "f1-score", "support"]]
                 .rename(columns={"f1-score": "f1"}).sort_values("f1"))
    cm = pd.DataFrame(confusion_matrix(y, y_pred, labels=classes), index=classes, columns=classes)

    wrong = y != y_pred
    mis = pd.DataFrame({
        "true": y[wrong],
        "predicted": y_pred[wrong],
        "true_rank": [int(np.where(ranked[i] == y[i])[0][0]) + 1 for i in np.where(wrong)[0]],
        "top3": [", ".join(ranked[i, :3]) for i in np.where(wrong)[0]],
        "margin": [float(S[i, order[i, 0]] - S[i, classes.index(y[i])]) for i in np.where(wrong)[0]],
        "snippet": [t[:160].replace("\n", " ") for t in test["text"].to_numpy()[wrong]],
    })
    pairs = (mis.groupby(["true", "predicted"]).size().rename("count").reset_index()
             .sort_values("count", ascending=False).reset_index(drop=True))

    return EvalResult(
        method=method, topk=topk, accuracy=accuracy_score(y, y_pred),
        macro_f1=f1_score(y, y_pred, average="macro", labels=classes, zero_division=0),
        weighted_f1=f1_score(y, y_pred, average="weighted", labels=classes, zero_division=0),
        per_class=per_class, confusion=cm, misclassified=mis, confused_pairs=pairs,
        seconds=time.time() - t0, meta={"n_train": len(train), "n_test": len(test)},
    )


def run(df: pd.DataFrame, methods=("tfidf", "minilm"), test_size=0.2, seed=42,
        ks=(1, 3, 5), min_per_class=3, encoders: dict | None = None):
    """Prepare, split once, and evaluate every method on the same split.
    A method that can't run (e.g. the embedding model can't be downloaded)
    is reported and skipped rather than aborting the comparison."""
    df, info = prepare(df, min_per_class)
    train, test = split(df, test_size, seed)
    results, errors = {}, {}
    for m in methods:
        try:
            results[m] = evaluate_method(m, train, test, ks, (encoders or {}).get(m))
        except Exception as e:  # noqa: BLE001 - surface any loader/model failure
            errors[m] = f"{type(e).__name__}: {e}"
    info.update({"n_train": len(train), "n_test": len(test), "seed": seed, "errors": errors})
    return results, info


def run_cv(df: pd.DataFrame, methods=("tfidf", "minilm"), n_splits=3, n_repeats=5,
           seed=42, ks=(1, 3, 5), min_per_class=3, encoders: dict | None = None):
    """Repeated stratified k-fold. After deduplication the Kaggle set is small
    (about 166 resumes, 25 categories), so one 80/20 split leaves 1-2 test
    resumes per category and metrics swing by several points between seeds.
    Averaging over n_splits x n_repeats folds gives mean +/- std instead.

    n_splits defaults to 3 because the smallest category keeps only 3 unique
    resumes; every fold must contain each category in its training part."""
    from sklearn.model_selection import RepeatedStratifiedKFold

    df, info = prepare(df, max(min_per_class, n_splits))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows, errors = [], {}
    for fold, (tr, te) in enumerate(rskf.split(df, df["category"])):
        train, test = df.iloc[tr], df.iloc[te]
        for m in methods:
            if m in errors:
                continue
            try:
                r = evaluate_method(m, train, test, ks, (encoders or {}).get(m))
                rows.append({"fold": fold, **r.summary()})
            except Exception as e:  # noqa: BLE001
                errors[m] = f"{type(e).__name__}: {e}"
    folds = pd.DataFrame(rows)
    info.update({"n_splits": n_splits, "n_repeats": n_repeats, "seed": seed, "errors": errors})
    if folds.empty:
        return folds, pd.DataFrame(), info
    metrics = [c for c in folds.columns if c.endswith("_acc") or c.endswith("_f1") or c == "accuracy"]
    agg = folds.groupby("method")[metrics].agg(["mean", "std"])
    summary = pd.DataFrame({c: agg[(c, "mean")].round(3).astype(str) + " ± " + agg[(c, "std")].round(3).astype(str)
                            for c in metrics})
    return folds, summary, info


def comparison_table(results: dict[str, EvalResult]) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results.values()]).set_index("method")


def plot_confusion(res: EvalResult, path: Path | None = None, normalize_rows=True):
    import matplotlib.pyplot as plt

    cm = res.confusion.astype(float)
    if normalize_rows:
        cm = cm.div(cm.sum(axis=1).replace(0, 1), axis=0)
    n = len(cm)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.42), max(5, n * 0.38)))
    im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1 if normalize_rows else None)
    ax.set_xticks(range(n), cm.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(n), cm.index, fontsize=8)
    ax.set_xlabel("Predicted category")
    ax.set_ylabel("True category")
    ax.set_title(f"Confusion matrix: {res.method} (row-normalised)" if normalize_rows
                 else f"Confusion matrix: {res.method}")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig


def save(results: dict[str, EvalResult], info: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    table = comparison_table(results) if results else pd.DataFrame()
    table.to_csv(out / "comparison.csv")
    for m, r in results.items():
        r.per_class.to_csv(out / f"per_class_{m}.csv")
        r.misclassified.to_csv(out / f"misclassified_{m}.csv", index=False)
        r.confused_pairs.to_csv(out / f"confused_pairs_{m}.csv", index=False)
        plot_confusion(r, out / f"confusion_{m}.png")
    (out / "metrics.json").write_text(json.dumps(
        {"data": info, "results": {m: r.summary() for m, r in results.items()}}, indent=2))
    return table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="labelled resume CSV")
    p.add_argument("--methods", nargs="+", default=["tfidf", "minilm"])
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    p.add_argument("--min-per-class", type=int, default=3)
    p.add_argument("--out", default="results")
    p.add_argument("--cv", action="store_true",
                   help="also run repeated stratified k-fold and report mean ± std")
    p.add_argument("--cv-splits", type=int, default=3)
    p.add_argument("--cv-repeats", type=int, default=5)
    a = p.parse_args(argv)

    df = load_resume_dataset(a.data)
    if a.cv:
        folds, summary, cinfo = run_cv(df, a.methods, a.cv_splits, a.cv_repeats, a.seed,
                                       tuple(a.k), a.min_per_class)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        folds.to_csv(out / "cv_folds.csv", index=False)
        summary.to_csv(out / "cv_summary.csv")
        print(f"Repeated stratified {a.cv_splits}-fold x {a.cv_repeats} "
              f"({cinfo['rows_used']} unique resumes, {cinfo['n_categories']} categories)")
        for m, err in cinfo["errors"].items():
            print(f"[skipped {m}] {err}")
        if len(summary):
            print(summary.to_string())
        print()
    results, info = run(df, a.methods, a.test_size, a.seed, tuple(a.k), a.min_per_class)
    print(f"Rows: {info['rows_raw']} raw -> {info['rows_used']} after dedup "
          f"({info['duplicates_removed']} duplicates removed); "
          f"{info['n_categories']} categories; train {info['n_train']} / test {info['n_test']}")
    for m, err in info["errors"].items():
        print(f"[skipped {m}] {err}")
    table = save(results, info, Path(a.out))
    if len(table):
        print(table.to_string())
        for m, r in results.items():
            print(f"\nWeakest categories ({m}):")
            print(r.per_class.head(5).round(3).to_string())
            if len(r.confused_pairs):
                print(f"Most confused ({m}):")
                print(r.confused_pairs.head(5).to_string(index=False))
    print(f"\nSaved results to {Path(a.out).resolve()}")


if __name__ == "__main__":
    main()
