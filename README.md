# Resume-to-Job Matcher: NLP Ranking System

Scores how well a resume fits a job description on a **0–100 scale**, reports the **top matching
keywords** and the **missing skills**, and ranks several resumes against one job. Built with
Python, scikit-learn, sentence-transformers, spaCy, pandas and Streamlit.

The repo includes a reproducible evaluation that compares a **TF-IDF + cosine similarity**
baseline with **all-MiniLM-L6-v2** sentence embeddings using top-k accuracy and F1 on a held-out
test set, plus an analysis of misclassified categories.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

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

Outputs in `results/`: `comparison.csv`, `metrics.json`, per-category scores, the most confused
category pairs, every misclassified resume, and a confusion-matrix PNG per method.

### Method

| Step | What happens |
|---|---|
| Cleaning | Lowercase; strip URLs, emails, phone numbers, non-ASCII and punctuation (keeping `c++`, `c#`, `node.js`) |
| Deduplication | Drop empty rows and duplicates on the cleaned text, **before** splitting, so the same resume can't sit in train and test |
| Lemmatization | spaCy `en_core_web_sm`, stopwords removed; skill names are protected (`aws` stays `aws`, not `aw`). Used for TF-IDF only |
| Split | One stratified 80/20 split (seed 42) shared by both methods |
| TF-IDF baseline | Unigrams + bigrams, sublinear TF, fitted on training resumes |
| Embeddings | all-MiniLM-L6-v2. Resumes are longer than its 256-token limit, so each is split into overlapping 180-word windows, embedded, and mean-pooled |
| Ranking | Each category's profile is the centroid of its training vectors; test resumes are ranked by cosine similarity to every profile |
| Metrics | Top-1/3/5 accuracy, accuracy, macro & weighted F1, per-category F1, confusion matrix, confused pairs |

### Results

Repeated stratified 3-fold × 5 on 166 unique resumes, 25 categories (`results/cv_summary.csv`):

| Model | Top-1 acc | Top-3 acc | Top-5 acc | Macro F1 |
|---|---|---|---|---|
| TF-IDF + cosine | 0.865 ± 0.048 | 0.947 ± 0.027 | 0.971 ± 0.021 | 0.830 ± 0.056 |
| all-MiniLM-L6-v2 | | | | |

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
  evaluate.py              held-out evaluation CLI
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
