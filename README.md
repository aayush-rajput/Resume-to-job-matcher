# Resume-to-Job Matcher: NLP Ranking System

Scores how well a resume fits a job description on a **0–100 scale**, reports the **top matching
keywords** and the **missing skills**, and ranks several resumes against one job. Built with
Python, scikit-learn, sentence-transformers, spaCy, pandas and Streamlit.

The repo includes a reproducible evaluation that compares a **TF-IDF + cosine similarity**
baseline with **all-MiniLM-L6-v2** sentence embeddings using top-k accuracy and F1 under repeated
stratified cross-validation, plus an analysis of misclassified categories.
**Finding:** the TF-IDF baseline beat zero-shot MiniLM (86.5% vs 72.1% top-1 accuracy).

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt    # includes the spaCy en_core_web_sm model
pip install -e .

streamlit run app.py                                     # the app
python -m pytest                                         # tests
```

The first run of the embedding model downloads all-MiniLM-L6-v2 (~90 MB) from Hugging Face.

## Evaluation

1. Download a labelled resume dataset into `data/`. The default is the Resume Dataset
   (`UpdatedResumeDataSet.csv`: 962 rows, columns `Category`, `Resume`, 25 categories), originally
   published on Kaggle by Gaurav Dutta; a mirror is on
   [Hugging Face](https://huggingface.co/datasets/brackozi/Resume/blob/main/UpdatedResumeDataSet.csv). The livecareer
   [Resume.csv](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) layout
   (`Resume_str`, `Category`) also works.
2. Run either the script or the notebook:

```bash
python -m rjm.evaluate --data data/UpdatedResumeDataSet.csv --cv --out results   # needs: pip install -e .
jupyter notebook notebooks/evaluation.ipynb
```

`--cv` adds repeated stratified 3-fold cross-validation (5 repeats) and reports mean ± std.
Use those numbers: after deduplication only 166 of the 962 rows are unique, so a single 80/20
split tests on 34 resumes (1–2 per category) and its metrics move by several points with the seed.
3 folds because the smallest category (PMO) keeps only 3 unique resumes.

Outputs in `results/`: `cv_summary.csv` and `cv_folds.csv` (cross-validation), plus for the single
split `comparison.csv`, `metrics.json`, per-category scores, the most confused category pairs, every
misclassified resume, and a confusion-matrix PNG per method.

### Method

| Step | What happens |
|---|---|
| Cleaning | Lowercase; strip URLs, emails, phone numbers, non-ASCII and punctuation (keeping `c++`, `c#`, `node.js`) |
| Deduplication | Drop empty rows and duplicates on the cleaned text, **before** splitting, so the same resume can't sit in train and test |
| Lemmatization | spaCy `en_core_web_sm`, stopwords removed; skill names are protected (`aws` stays `aws`, not `aw`). Used for TF-IDF only |
| Split | Repeated stratified 3-fold cross-validation, 5 repeats (15 folds, seed 42), identical folds for both methods; plus one stratified 80/20 split for per-category error analysis |
| TF-IDF baseline | Unigrams + bigrams, sublinear TF, fitted on training resumes |
| Embeddings | all-MiniLM-L6-v2. Resumes are longer than its 256-token limit, so each is split into overlapping 180-word windows, embedded, and mean-pooled |
| Ranking | Each category's profile is the centroid of its training vectors; test resumes are ranked by cosine similarity to every profile |
| Metrics | Top-1/3/5 accuracy, accuracy, macro & weighted F1, per-category F1, confusion matrix, confused pairs |

### Results

Repeated stratified 3-fold × 5 on 166 unique resumes, 25 categories (`results/cv_summary.csv`):

| Model | Top-1 acc | Top-3 acc | Top-5 acc | Macro F1 |
|---|---|---|---|---|
| TF-IDF + cosine | 0.865 ± 0.048 | 0.947 ± 0.027 | 0.971 ± 0.021 | 0.830 ± 0.056 |
| all-MiniLM-L6-v2 (zero-shot) | 0.721 ± 0.036 | 0.892 ± 0.047 | 0.936 ± 0.041 | 0.675 ± 0.056 |

TF-IDF outperformed zero-shot MiniLM. Categories in this dataset are defined by distinctive
keywords (e.g. "Solidity", "SAP", "payroll"), which TF-IDF weights directly, while MiniLM was not
trained on resumes and averaging chunk embeddings blurs those signals. MiniLM's errors are mostly
between related roles (Data Science vs Python Developer), which is why the gap narrows at top-3.
Fine-tuning the embedding model on resume data is the natural next experiment.

## How the 0–100 score works

```
score = 100 × (0.6 × semantic similarity + 0.4 × skill coverage)
```

* **Semantic similarity**: cosine between resume and JD (MiniLM or TF-IDF), rescaled from the
  model's typical range to 0–1 (`calib` in `src/rjm/models.py`).
* **Skill coverage**: share of the JD's skills found in the resume, weighted by how often the JD
  mentions each one. If the JD names no known skill, the score is similarity alone.
* **Top keywords**: terms contributing most to the TF-IDF cosine between the two texts.
* **Missing skills**: skills spaCy finds in the JD but not in the resume.

Skills come from a spaCy `PhraseMatcher` over `data/skills.txt` (~180 skills with aliases,
e.g. `PostgreSQL|Postgres`). Add a line to extend it.

## Project layout

```
app.py                     Streamlit app: single match + rank many resumes
src/rjm/
  preprocess.py            cleaning, lemmatization, dataset loading, dedup
  skills.py                spaCy skill extraction, skill-gap report
  models.py                TfidfEncoder, EmbeddingEncoder (MiniLM, chunked)
  scoring.py               0–100 score, keywords, ranking
  evaluate.py              evaluation CLI (cross-validation + held-out split)
notebooks/evaluation.ipynb evaluation walkthrough with plots
scripts/
  make_sample_data.py      synthetic smoke-test data (not for reporting)
  build_notebook.py        regenerates the notebook
data/skills.txt            skill vocabulary
tests/                     pytest suite (runs offline)
```

## Deploying the app

Push to GitHub, then on [Streamlit Community Cloud](https://streamlit.io/cloud) choose the repo
and `app.py`. `requirements.txt` installs the spaCy model directly, so nothing else is needed.

## Limitations

* Category-level labels stand in for resume–JD relevance judgements; pairwise labelled data would
  evaluate the 0–100 score directly.
* Skill matching is dictionary-based: unknown or misspelled skills are missed.
* The score weights (0.6 / 0.4) and calibration ranges are heuristics, not learned.
