"""Builds notebooks/evaluation.ipynb (kept as code so diffs stay readable).

    python scripts/build_notebook.py
"""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
    md("""# Resume-to-Job Matcher: evaluation

Compares a **TF-IDF + cosine similarity** baseline with **all-MiniLM-L6-v2** sentence embeddings.

**Task.** For each held-out resume, rank job categories by fit. A category's profile is the
centroid of its training resumes' vectors; test resumes are ranked against the profiles by cosine
similarity.

**Metrics.** Top-k accuracy (k = 1, 3, 5), accuracy and macro/weighted F1 of the top-1 prediction,
per-category F1, and an analysis of misclassified categories.

**Data.** Set `DATA_PATH` to a labelled resume CSV (e.g. Kaggle *UpdatedResumeDataSet.csv*, columns
`Category`, `Resume`). If it isn't there, the notebook falls back to the synthetic smoke-test set
from `scripts/make_sample_data.py`, whose numbers mean nothing beyond "the pipeline runs"."""),
    code("""import sys, subprocess
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import matplotlib.pyplot as plt
from rjm.preprocess import load_resume_dataset, deduplicate, lemmatize, clean_text
from rjm import evaluate as ev

DATA_PATH = ROOT / "data" / "UpdatedResumeDataSet.csv"
METHODS = ["tfidf", "minilm"]
SEED, TEST_SIZE = 42, 0.2

if not DATA_PATH.exists():
    print(f"{DATA_PATH.name} not found: using the SYNTHETIC sample set")
    DATA_PATH = ROOT / "data" / "sample_resumes.csv"
    if not DATA_PATH.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_data.py"),
                        "--out", str(DATA_PATH)], check=True)
raw = load_resume_dataset(DATA_PATH)
raw.head()"""),
    md("## 1. Data cleaning\nDeduplication on normalised text, then stopword removal and lemmatization (spaCy) for the TF-IDF input."),
    code("""df, info = ev.prepare(raw, min_per_class=3)
print(f"{info['rows_raw']} rows -> {info['rows_used']} after removing {info['duplicates_removed']} duplicates")
if info["dropped_categories"]:
    print("Dropped (fewer than 3 unique resumes):", info["dropped_categories"])
ax = df["category"].value_counts().sort_values().plot.barh(figsize=(7, max(3, 0.28 * df['category'].nunique())))
ax.set_title("Unique resumes per category"); ax.set_xlabel("resumes"); plt.tight_layout()"""),
    code("""example = df["text"].iloc[0]
print("RAW:       ", example[:300].replace("\\n", " "))
print("\\nCLEANED:   ", clean_text(example)[:300])
print("\\nLEMMATIZED:", lemmatize([example])[0][:300])"""),
    md("## 2. Train/test split and evaluation\nOne stratified split, shared by both methods. A method that can't load (e.g. no internet to download MiniLM) is reported and skipped."),
    code("""results, run_info = ev.run(raw, methods=METHODS, test_size=TEST_SIZE, seed=SEED, ks=(1, 3, 5))
print(f"train {run_info['n_train']} / test {run_info['n_test']}")
for m, err in run_info["errors"].items():
    print(f"skipped {m}: {err}")
table = ev.comparison_table(results)
table"""),
    code("""cols = [c for c in ["top1_acc", "top3_acc", "top5_acc", "macro_f1"] if c in table]
ax = table[cols].T.plot.bar(figsize=(7, 3.5), rot=0)
ax.set_ylim(0, 1.05); ax.set_ylabel("score"); ax.set_title("TF-IDF vs MiniLM on the held-out set")
ax.grid(axis="y", alpha=.3); plt.tight_layout()"""),
    md("## 2b. Repeated cross-validation\nAfter deduplication the dataset is small, so a single split is noisy. Repeated stratified 3-fold (5 repeats) gives mean ± std; quote these numbers."),
    code("""folds, cv_summary, cv_info = ev.run_cv(raw, methods=METHODS, n_splits=3, n_repeats=5, seed=SEED)
for m, err in cv_info["errors"].items():
    print(f"skipped {m}: {err}")
cv_summary"""),
    md("## 3. Per-category results"),
    code("""per_class = pd.concat({m: r.per_class["f1"] for m, r in results.items()}, axis=1)
if len(results) == 2:
    per_class["delta (minilm - tfidf)"] = per_class["minilm"] - per_class["tfidf"]
per_class.sort_values(per_class.columns[0]).round(3)"""),
    code("""for r in results.values():
    ev.plot_confusion(r)
    plt.show()"""),
    md("## 4. Misclassified categories\nWhich categories get confused, how far down the true category was ranked, and examples."),
    code("""for m, r in results.items():
    print(f"=== {m}: {len(r.misclassified)} misclassified of {run_info['n_test']} ===")
    display(r.confused_pairs.head(10))"""),
    code("""for m, r in results.items():
    print(f"=== {m}: lowest-margin errors (closest calls) ===")
    display(r.misclassified.sort_values("margin").head(8))"""),
    md("""### Notes for the write-up
Fill these in from the tables above after running on the real dataset:
* Which method wins on top-1 accuracy and macro F1, and by how much.
* Whether top-3 accuracy closes the gap (errors between related categories rather than random ones).
* The most confused pairs (often overlapping roles, e.g. Python Developer vs Data Science) and why
  embeddings help or don't there."""),
    md("## 5. Save artefacts"),
    code("""ev.save(results, run_info, ROOT / "results")
print("Saved to", ROOT / "results")"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
out = Path(__file__).resolve().parents[1] / "notebooks" / "evaluation.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("Wrote", out)
