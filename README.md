# Sentiment Analysis with NLP — IMDb Reviews (University Project)

Reproducible **binary sentiment** pipeline (negative / positive) using **pandas**, **scikit-learn**, **NLTK**, and the public **Stanford/Hugging Face IMDb** dataset. It trains **BoW** and **TF–IDF** features with **Logistic Regression** and **Multinomial Naive Bayes**, prints full metrics and saves plots under `outputs/`.

## Repository layout

```text
infinix/
├── README.md                  # Runbook (this file)
├── REPORT.md                  # Full coursework-style narrative report
├── requirements.txt           # Core dependencies
├── requirements-lstm.txt      # Optional TensorFlow stack for bonus LSTM
├── .gitignore
├── docs/
│   ├── PRESENTATION.md        # 10–12 slide deck outline (paste into PowerPoint)
│   └── SAMPLE_OUTPUTS.md      # Describes expected figures / logs
└── src/
    ├── sentiment_pipeline.py  # Main classical ML pipeline (+ word clouds)
    └── lstm_bonus.py          # Optional deep-learning baseline (TensorFlow)
```

## Dataset source

- Hugging Face: [https://huggingface.co/datasets/imdb](https://huggingface.co/datasets/imdb)  
- Original research lineage: Stanford **Large Movie Review Dataset** (IMDb polarity). Mirror whichever citation style your syllabus requires.

## Prerequisites

- Python **3.10+** recommended (validated on **3.11**).  
- ~1–2 GB free disk cache for first-time Hugging Face download (approximate).

## Step-by-step: create environment and run

### 1) Open a terminal in the project root

Example (PowerShell):

```powershell
cd "C:\Users\K B Taredars\OneDrive\Pictures\infinix"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2) Run the classical pipeline

Full corpus (_concatenates_ canonical train + test splits, then stratifies anew — see `REPORT.md` for limits vs strict benchmarks):

```powershell
python src/sentiment_pipeline.py
```

Faster sanity check (~1–3 minutes typical laptop CPU after cache warm-up):

```powershell
python src/sentiment_pipeline.py --max_samples 4000
```

Optional: use **Porter stemming** instead of lemmatization:

```powershell
python src/sentiment_pipeline.py --max_samples 8000 --use_stemming
```

### 3) Inspect outputs

After a successful run:

- `outputs/metrics_summary.csv`
- `outputs/metrics_bar_chart.png`
- `outputs/confusion_*.png` (one per model/feature combination)
- `outputs/wordcloud_positive.png`
- `outputs/wordcloud_negative.png`

### 4) Bonus LSTM model (optional)

Install extra dependencies (CPU-focused wheel name may vary):

```powershell
pip install -r requirements-lstm.txt
python src/lstm_bonus.py --limit 6000 --epochs 2 --batch_size 64
```

Produces `outputs/lstm_training_history.csv` and optionally `outputs/lstm_bonus_best.keras` when improvement occurs.

### 5) NLTK data

Stopwords `punkt` / WordNet bundles download automatically when you run `sentiment_pipeline.py`. Offline labs can pre-fetch once with Python:

```powershell
python -c "import nltk; packs=['punkt','punkt_tab','stopwords','wordnet','omw-1.4'];
[nltk.download(p) for p in packs]"
```

## Tools & libraries

| Area        | Packages |
| ---------- | --------- |
| Data       | `pandas`, `numpy` |
| ML         | `scikit-learn` |
| NLP        | `nltk` (+ optional SpaCy swaps if instructors require) |
| Data ingest| `datasets` (Hugging Face) |
| Plots      | `matplotlib`, `seaborn`, `wordcloud` |
| Bonus DL   | TensorFlow/Keras |

## Troubleshooting

- **Slow first run**: The IMDb archive downloads and caches (~tens of seconds to minutes depending on bandwidth).  
- **Windows symlink warnings from Hugging Face**: Harmless cache note; optionally enable Developer Mode for symlink support.  
- **SSL / institute proxy blocks NLTK downloader**: rerun after connecting to unrestricted network or vendor SSL certificate trust store fixes.  

## Connecting to SpaCy (if your syllabus mandates it)

This project intentionally standardizes on **NLTK** for lighter installs. Swap-in pattern (not pre-wired):

1. `pip install spacy`
2. `python -m spacy download en_core_web_sm`
3. Replace `word_tokenize` + lemmatizer block with SpaCy `.tokenize`/`.nlp.pipe` preprocessing while keeping sklearn stages identical.

Document any substitution in your report appendix.

---

## Deploying to GitHub (publish the project)

> “Deploy” here means **hosting source + instructions** publicly (not deploying a GPU API). Typical coursework expects a public repo peers can clone.

### A) Initialize Git locally (first time only)

From the repo root:

```powershell
git init -b main
git add README.md REPORT.md requirements.txt requirements-lstm.txt .gitignore src docs
git commit -m "Initial commit: IMDb sentiment NLP project"
```

> `outputs/` is ignored on purpose — regenerate plots after clone so graders see your process (`python src/sentiment_pipeline.py`).

### B) Create a remote repository on GitHub

On [https://github.com/new](https://github.com/new) create an empty repo (example name `nlp-imdb-sentiment`). **Do not** add a conflicting README/license if pushing an existing folder.

Copy the HTTPS URL GitHub displays, then:

```powershell
git remote add origin https://github.com/<YOUR_USER>/nlp-imdb-sentiment.git
git push -u origin main
```

### C) Showcase artifacts

1. Optionally export `docs/PRESENTATION.md` into PowerPoint/Google Slides.  
2. Add **screenshots**: run the pipeline locally, screenshot console + a couple of PNGs (`outputs/metrics_bar_chart.png`, a confusion matrix).  
3. Embed those screenshots in your slide deck appendix or `README` using GitHub-relative image Markdown if you decide to commit a `screenshots/` folder (remove wildcard ignore or store under `assets/` tracked).

Need private hosting? Replace GitHub remote with institutional GitLab equivalents following the same workflow.

---

## Licensing & citations

Always cite Hugging Face + Stanford lineage IMDb dataset in bibliography text your institution supplies. Narrative/report text in `REPORT.md` is authored for reproducibility—not a substitution for rewriting in your personal academic voice unless policy explicitly allows verbatim inclusion.
