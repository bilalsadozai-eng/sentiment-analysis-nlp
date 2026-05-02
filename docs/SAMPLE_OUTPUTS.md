# Sample output screenshots (what to capture for your submission)

Generate real images locally (`python src/sentiment_pipeline.py`) then capture windows for PDF/slides. Filenames correspond to freshly created `outputs/` artifacts.

## 1) Console log (classification reports)

Expect blocks similar to sklearn `classification_report` tables for:

- Bag-of-Words + Logistic Regression  
- Bag-of-Words + Multinomial Naive Bayes  
- TF–IDF + Logistic Regression  
- TF–IDF + Multinomial Naive Bayes  

Screenshot tip: Crop to one full report + the accuracy/precision/recall/F1 banner line underneath for readability.

Example qualitative pattern (tiny subset exploratory run only — **always caption** your subset size / seed):

```
Train rows: 480, Test rows: 120

BOW + Logistic Regression
               precision ...
...
Accuracy 0.8167 | Precision 0.8431 | Recall 0.7544 | F1 0.7963
```

## 2) Aggregated CSV preview

After run, open `outputs/metrics_summary.csv` with Excel/LibreOffice. Screenshot sorted table emphasizing four pipeline rows numeric columns Accuracy / Precision / Recall / F1. Visual crispness boosts rubric readability.

## 3) Metric comparison chart

Capture `outputs/metrics_bar_chart.png` — Seaborn categorical bars comparing four setups across four scalar metrics hues. Narrate verbally which bars dominate which metric emphasizing trade-offs (precision vs recall divergence).

## 4) Confusion matrices

Screenshot one or two illustrative heatmaps (`outputs/confusion_*.png`). Pair contrasting models (example: logistic regression vs naive Bayes on same vectorization) juxtaposing asymmetric false negatives vs positives. Include color legend visibly.

## 5) Positive word cloud

Embed `outputs/wordcloud_positive.png` — anticipates frequent normalized tokens after cleaning among positive excerpts sample (pipeline uses first chunks for speed). Caption limitations: exploratory not causal inference artifact.

## 6) Negative word cloud

Analogous negative emphasis `outputs/wordcloud_negative.png`. Mention stopword removal caveat if obvious emotional intensifiers vanished — invites discussion methodological nuance examiner often rewards.

## 7) Optional bonus LSTM

If executing `python src/lstm_bonus.py`, screenshot terminal tail showing hold-out classification report snippet.

Supplement spreadsheet `outputs/lstm_training_history.csv` mini-line chart recreated quickly (Excel sparkline) capturing training vs validation accuracy progression across epochs emphasizing **overfitting watch** plateau detection story.

---

## Presentation integration suggestion

Slides order: Dataset → preprocessing diagram → methodology → consolidated metrics screenshot → single confusion pairing → aesthetics word clouds → concluding limitations.

Maintain honest captions: cite dataset link, preprocessing toggles (`--max_samples`), random seed `42`.
