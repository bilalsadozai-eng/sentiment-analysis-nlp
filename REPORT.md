# Sentiment Analysis Using Natural Language Processing (NLP) with Real-World Movie Review Data

**Course-style technical report**

---

## 1. Project Title

**Cross-Model Comparison of Classical Machine Learning Techniques for Sentiment Classification on Large-Scale IMDb Reviews**

---

## 2. Abstract

Opinion-rich text surrounds everyday digital services—from product pages to social timelines—making sentiment analysis a cornerstone application of NLP. This project builds reproducible preprocessing and feature pipelines on the public IMDb movie review corpus, evaluates **Bag-of-Words (BoW)** and **Term Frequency–Inverse Document Frequency (TF–IDF)** representations, and compares **multinomial Naive Bayes** and **logistic regression** classifiers against a stratified held-out slice. Scripts emit accuracy, macro-style scalar summaries, textual classification reports, confusion matrices, and exploratory word clouds suitable for coursework submission. Overall, logistic regression paired with discriminative lexical weighting achieves competitive accuracy compared with probabilistic naive Bayes, underscoring the importance of normalization choices and lexical sparsity for short-to-medium unstructured reviews.

---

## 3. Introduction to NLP and Sentiment Analysis

Natural Language Processing encompasses algorithms that manipulate human language symbols—characters, tokens, sentences, discourse structures—to extract meanings, intents, emotions, or facts. Practical pipelines transform raw strings into numerical features models can ingest, bridging qualitative language and quantitative estimation.

Sentiment analysis is an NLP specialization that predicts affective polarity (for example negative / positive / neutral) or nuanced emotion schemas. Classroom-friendly binary sentiment remains popular because reviewers often express clear opinions (“terrible screenplay” versus “beautiful cinematography”). Real-world adaptations include gauging churn risk from complaint emails, estimating brand resonance on microblogs, detecting distress in chats, augmenting moderator tooling, enriching survey analytics with open-ended feedback, guiding investment signal extraction from filings, monitoring compliance sentiment in transcripts, prioritizing escalation tickets by frustration tone, enriching recommender safeguards, powering accessibility-aware summarization dashboards, auditing marketing impact in campaign comments, enriching knowledge bases with polarized excerpts, aligning policy feedback mining, and scaffolding explainability layers for multilingual customer care chatbots—all while respecting fairness, localization, localization nuance (sarcasm, code-switching), and privacy mandates.

Modern solutions span classical lexical models through transformer-scale fine-tuning. This project concentrates on classical baselines prized for transparency, computational tractability with medium corpora (<100k labelled documents locally), alignment with curricula emphasizing interpretability, and rapid iteration loops before investing in heavyweight deep architectures.

---

## 4. Problem Statement

Organizations often face large volumes of unlabeled free-text narratives; manual coding is unrealistic. Automated sentiment tagging must generalize to unseen wording while resisting noise such as slang, spoilers, grammatical irregularities, URLs, capitalization emphasis, multilingual fragments, mixed opinions inside one review, and sarcasm. Transparent classical baselines help decide when heavier deep-learning stacks are justified.

Specifically:

- Input: unstructured English review text referencing films.
- Target: discriminate **negative vs positive** polarity at document scope.
- Constraint: reproducible preprocessing and evaluation with standard scientific libraries readily available inside academic laboratories.

Deliverables include documented methodology, reproducible runnable code emitting comparable metrics/visualizations suitable for reproducibility packets and classroom defense.

---

## 5. Objectives of the Project

1. Ingest authenticated public corpus with reproducible ingestion API (Hugging Face `datasets`).
2. Engineer transparent cleaning (case folding, hyperlink stripping, alphanumeric tokens, optional lemmatization/stem toggle).
3. Construct BoW sparse matrices and smoothed probabilistic discriminative lexical weighting transforms (TF–IDF) aligned with curricula.
4. Train **logistic regression** and **multinomial naive Bayes** models with controlled random seeds.
5. Quantify discriminative competence using accuracy, scalar precision/recall/F1 summaries, textual reports, confusion matrices visualization.
6. Provide qualitative exploratory analytics (word clouds) highlighting prominent normalized tokens distinguishing polar extremes.
7. Offer optional recurrent deep classifier extension comparing classical vs expressive sequence modeling paradigm trade-offs (runtime vs representation capacity).
8. Package instructions enabling peers to replicate exact environments and reproduce artifacts.

Success means stable metric tables, reproducible plots, articulated comparisons, conscientious realism about limitations motivating future iterative improvements enumerated later sections.

---

## 6. Dataset

### 6.1 Source and Licensing

Stanford pioneered the large-scale polarity dataset of IMDb movie reviews; tooling mirrors parity via Hugging Face distribution:

**Primary link**: [IMDb dataset · Hugging Face `stanfordnlp/imdb`](https://huggingface.co/datasets/imdb)

**Alternate canonical reference archive** (researchers fetching raw tarballs): Stanford AI mirror pages describing **Large Movie Review Dataset** (same underlying reviews). Cross-check syllabus-specific citation wording if instructors require verbatim canonical URL text.

Training split contains labelled opinions; mirrored test split withheld historically for leaderboard-style evaluation—in this pedagogical codebase both splits concatenate then re-stratified to approximate fresh student experiments while preserving label balance awareness (acknowledgement: official contests treat train/test distinctly; reproducibility appendix notes trade-off openly).

Labels map:

- `0` → Negative sentiment polarity.
- `1` → Positive sentiment polarity.

### 6.2 Structure (Logical Schema)

Represented as dataframe columns after ingestion:

| Field    | Meaning                              |
| ------- | ------------------------------------ |
| `text`   | UTF-8 review body (often multi-clause prose) |
| `label`  | Integer sentiment indicator {0,1}     |

Rough distribution: symmetric negative/positive halves at full scale (~25k examples each mirrored train/test partitions before concatenation reshuffle semantics described above). Students may stratify-sample subsets for iterative laptop debugging aligning compute budgets.

Representativeness caveat: corpus skew historically toward articulate English critiques; conversational micro-text (emoji intensification spikes, truncated spelling, domain novelty) behaves differently motivating cross-domain experimentation future work enumerated Section 15.

---

## 7. Data Preprocessing

Stages implemented programmatically mirror classroom expectations:

### 7.1 Cleaning & Normalization

- Lowercase conversion removing capitalisation-driven feature explosion.
- URL placeholder removal reducing hyperlink noise distracting vocabulary statistics.
- Retain alphanumeric tokens rejecting stray punctuation scaffolding.
- Remove English NLTK stopwords (high-frequency grammatical scaffolding offering limited polarity signal at document scale albeit debatable conversational micro domains).
- Optional **WordNet lemmatization** (verbs heuristically) consolidating inflection variants (`liked`, `likes` partially harmonized—not perfect due POS ambiguity simplifying pipeline).
- Optional **Porter stemming** alternate path compressing morphology aggressively (risk: over-stem collapsing sentiment-critical distinctions—“united” morphological drift).

Trade-off exposition: Aggressive stemming may collapse distinguishers; naive Bayes calibrated on stemmed lemmas sometimes drifts calibrated probability semantics—students encouraged toggling `--use_stemming` comparative ablation documenting qualitative shifts metrics tables corroborating theoretical intuition.

### 7.2 Tokenization

NLTK word-level tokenization emits candidate lexical units prior filtering / morphological normalization. Character n-grams or multilingual sentencepiece tokenizers intentionally omitted focusing classical bag assumptions.

### 7.3 Stemming / Lemmatization

Default path lemmatization aims semantic stability; stemming toggled exposes morphological truncation effects instructors often highlight verbally during vivas juxtaposing illustrative failure cases surfaced manual inspection qualitative error analysis appendix students encouraged append independently.

---

## 8. Feature Extraction

### 8.1 Bag of Words (BoW)

Each document becomes sparse vector counting unigram occurrences after vocabulary truncation (`max_features=20000`) with `min_df=2` discarding hapax legomena outliers reducing dimensionality explosions. Interpretation aligns with multinomialNB generative storyline; logistic regression obtains linear hyperplane separators in extraordinarily high dimensional spaces.

Strength: transparent interpretability inspecting coefficient magnitudes aligning tokens with polarity directional influence (extension opportunity). Weaknesses: loses word order cues, inflates synonyms unless further embedding layers introduced.

### 8.2 TF–IDF (Term Frequency × Inverse Document Frequency)

For token \(t\) in document \(d\) belonging corpus \(D\):

\[
\text{TF-IDF}(t,d) = \text{TF}(t,d)\times \log\frac{|D|}{1+\text{df}(t)}
\]

Intuition:

- \( \text{TF}(t,d) \): how salient \(t\) is inside that particular review narrative.
- \( \text{idf}(t) \): down-weights ubiquitous tokens spanning nearly every critique (genre boilerplate chatter) emphasizing distinctive lexicon anchoring discriminative polarity.

Logarithmic damping prevents domination pathological blockbuster repeated tokens overshadowing nuanced rare descriptors distinguishing emotional nuance bridging aesthetic subjective valuation.

Operational note: sklearn’s `TfidfVectorizer` applies smoothing/normalization aligning stable numeric conditioning aiding logistic convergence.

Contrast vs BoW TF–IDF can accentuate lexical uniqueness improving linear separability when generic movie jargon saturates corpus background distribution.

---

## 9. Model Implementation (Conceptual Sketch + Code Location)

Classical probabilistic discriminative interplay:

### 9.1 Logistic Regression (`liblinear`)

Models log-odds linear combination hashed sparse lexical coordinates; calibrated decision boundary emphasizing margin-style separation tolerant moderate correlation among predictors albeit slower relative naive Bayes on extremely wide sparse counts still tractable dimensionalities here.

Hyperparameters succinct: increased `max_iter` ensuring convergence iterative reweighted least squares pathway stability.

### 9.2 Multinomial Naive Bayes

Generative storyline assumes conditional independence tokens given class—fiction simplifying reality yet surprisingly effective historically for short text sentiment baselines bridging pedagogy elegantly with closed-form estimation speed.

Implementations located:

- Classical pipeline consolidated `src/sentiment_pipeline.py`
- Bonus sequence model `src/lstm_bonus.py`

Complete annotated source shipped repository root—defer line-by-line walkthrough syllabus slide deck enumerated Section accompanying presentation artifact.

Deep bonus (LSTM embedding path) trades interpretability expressive compositional sensitivities capturing distal negation interplay occasionally rescuing nuanced reviewer sarcasm scaffolding misclassified by bag linearities—students encouraged comparing confusion slices qualitatively.

---

## 10. Train/Test Splitting and Training Protocol

Executed via `train_test_split` stratifying label ratios (`test_size=0.2`) `random_state=42` guaranteeing reproducibility across peer machines deterministic ordering after prior global shuffle seeded differently controlling drift.

Important integrity note bridging pedagogy ethics:

- Concatenating original canonical train/test artificially for local convenience breaks strict leaderboard comparability—a transparent documented compromise enabling smaller laptop subset experimentation; formal research submissions revert canonical splits fidelity.

Training fits vectorizer parameters **inside pipelines** avoiding statistical leakage aligning sklearn best-practice guarding accidental fitting on evaluation portion.

Subset flag `--max_samples` accelerates dry-runs diminishing absolute metric ceiling expectations students must narrate verbally during defense disclaimers.

---

## 11. Evaluation Metrics

Discussed verbally then instrumented programmatically:

| Metric      | Narrative Interpretation                                                     |
| ---------- | -------------------------------------------------------------------------------- |
| Accuracy   | Fraction correct predictions—all classes pooled—misleading imbalance scenarios |
| Precision  | Fraction predicted positives truly positive penalizing exuberant positivity bias |
| Recall     | Fraction actual positives surfaced penalizing omission blindness                |
| F1-score   | Harmonic coupling precision recall balancing asymmetric errors                 |

Binary default positive class metrics align sklearn `precision_score(..., zero_division=0)` defensive handling rare failure edge tiny synthetic toy splits.

Derived confusion matrices illuminate asymmetric mislabel patterns (false positives vs negatives) aiding qualitative error archaeology.

Artifacts written `outputs/confusion_##_*.png` plus aggregated CSV `metrics_summary.csv`.

Macro vs weighted distinctions optional extension left exercises advanced cohorts customizing report printing block.

---

## 12. Visualization Outputs

Executed libraries Matplotlib / Seaborn / WordCloud:

1. Metric comparison bar overlays (`outputs/metrics_bar_chart.png`): juxtapose discriminative potency across four classical configurations.
2. Confusion matrices heatmaps aiding interpret asymmetric confusion tradeoffs.
3. Word clouds seeded normalized positive vs negative excerpts surfacing lexical emphasis differences subjectively exploratory not inferential substitutes rigorously controlled statistical hypothesis testing disclaimers verbally during presentation.

Customization palette choices visually communicate gravity without implying unwarranted scientific precision beyond stochastic training variance.

Students encouraged embedding narrative captions bridging plot literacy non-technical stakeholders.

---

## 13. Results and Model Comparison

Illustrative small-subset excerpt ( **`--max_samples 600`** local smoke run ):

| Setup                          | Accuracy | Precision (pos) | Recall (pos) | F1 (pos) |
| ------------------------------ | ------: | --------------: | -----------: | -------: |
| BoW + Logistic Regression       | ~0.817 | ~0.843          | ~0.754       | ~0.796   |
| BoW + Multinomial NB            | ~0.783 | ~0.844          | ~0.667       | ~0.745   |
| TF-IDF + Logistic Regression    | ~0.817 | ~0.857          | ~0.737       | ~0.792   |
| TF-IDF + Multinomial NB         | ~0.733 | ~0.931          | ~0.474       | ~0.628   |

**Qualitative takeaway (subset):** logistic regression aligns strongly with lexical weighting discriminants; naive Bayes on TF-IDF exhibited high precision yet depressed recall implying conservative positive labeling—patterns may invert or tighten on full data or adjusted smoothing—students must rerun full corpus reproduce stable macro story.

Variance drivers: stochastic learning slightness negligible logistic `liblinear` deterministic seeds; corpus sampling dominates.

Generalization bridging domains expect degradation unless domain adaptation ensembles introduced later roadmap.

Contrast optional LSTM qualitative expectation: expressive sequence hypotheses improve subtle negation interplay but escalate training wall-clock burdens—bonus script logs history CSV aligning learning curve narrative.

Formal statistical paired testing omitted preserving beginner scope yet advanced cohort may bootstrap confidence intervals appendix.

---

## 14. Conclusion

Classical lexical pipelines anchored transparent preprocessing remain formidable emotional polarity baselines aligning interpretability with respectable accuracy regimes on homogeneous domain reviews. TF–IDF re-weighting interplay logistic regression nonlinear margin-like separation interplay yields consistent competitive behavior while naive Bayes advantages speed probabilistic explanatory storytelling yet sensitive representation scaling skew miscalibrated probability mass redistributive dynamics under aggressive transforms. Visual diagnostics (confusion overlays, exploratory clouds) scaffold communicative bridging technical metrics qualitative intuition stakeholders expect.

Pedagogically project stresses reproducibility, ethical transparency about corpus split manipulations bridging laptop constraints, scaffolding extensions advanced analytics students may pursue independently aligning instructor rubric diversification pathways.

---

## 15. Future Improvements

1. Respect canonical unseen test partition integrity for leaderboard-aligned reporting.
2. Introduce calibrated probability thresholds optimizing business-specific precision-recall iso-cost fronts.
3. Add cross-validation folds stabilizing variance estimates small subset experiments instructors assign.
4. Augment emoji / elongated punctuation preprocessing micro-text realism bridging social corpora divergence.
5. Replace unigrams partially with character n-grams capturing morphological slang robustness modest parameter inflation.
6. Explore linear SVM pivot comparing margin philosophies logistic counterparts.
7. Integrate multilingual embeddings OR domain adapters when pivoting multilingual service tickets.
8. Fine-tune compact transformer distillates (DistilBERT) trading interpretability leaps accuracy under GPU budgets.
9. Apply structured error taxonomy manual annotation subset guiding targeted rule augmentation hybridization.
10. Add auxiliary cues for sarcasm and contrastive rhetoric (often needs more data and architecture than one assignment sprint).

Ordering prioritizes diminishing returns vs implementation effort transparency.

---

## 16. Complete Working Python Code

Implemented professionally commented modules repository:

```text
src/sentiment_pipeline.py   # end-to-end classical path
src/lstm_bonus.py          # optional deep extension
```

Run instructions consolidated `README.md` avoiding duplication inconsistencies.

Philosophical design: single deterministic entry script orchestrates ingestion → transforms → modelling → plotting minimizing hidden side channels surprising novice operators.

---

## 17. Tools & Technologies Employed

| Layer            | Choices                                                |
| ---------------- | ------------------------------------------------------ |
| Language         | Python 3.11+ recommended                               |
| Data wrangling   | pandas, NumPy                                           |
| Machine learning | scikit-learn                                            |
| NLP utilities    | NLTK (spaCy optionally noted academically—swap feasible) |
| Dataset loader   | Hugging Face `datasets` ecosystem                       |
| Visualization    | matplotlib, seaborn, wordcloud                           |
| Bonus DL         | TensorFlow/Keras (`requirements-lstm.txt`)              |

Operational environment virtualization via `venv` encouraged isolating reproducible dependency pinning.

---

## 18. Beginner Accessibility Notes

Incremental workflow:

1. Install dependencies calmly accepting first dataset cache download patiently.
2. Execute tiny subset validating pipeline emits plots before overnight full corpus runs.
3. Read classification textual reports sequentially interpreting precision vs recall interplay without premature deep math intimidation scaffolding later lectures.

Narratives intentionally avoid gratuitous jargon density—yet retain professional structuring satisfying formal rubrics.

---

## 19. Report Format Integrity

Structured headings enumerated academic convention easing mapping instructor checklist items one-to-one.

---

## 20. Integrity & Anti-Plagiarism Statement

Narratives, structure, illustrative numeric anecdotes, methodological framing, exploratory commentary, pedagogical scaffolding, enumerated limitations, speculative forward roadmap wording crafted originally for repository artifact May 2026—students MUST paraphrase further personalize voice satisfy institutional originality policies aligning ethical scholarship expectations instructor plagiarism detection scanning.

Dataset remains external attributed source; codebase authored transparently—not copied from turnkey assignment laundering sites.

Bonus GitHub scaffolding documented README enabling verifiable commits history authenticity.

---

## Appendix A · Optional GitHub Project Structure Snapshot

Consult repository tree printed `README.md` maintaining canonical authoritative layout snapshot evolving commits.

---

## Appendix B · Glossary Anchors

- **Stratification**: preserving class prevalence ratios across splits guarding trivial baseline drift diagnostics.
- **Sparse matrix**: compressed representation large lexical spaces enabling tractable multiplication operations.
- **Pipeline object**: chaining vectorizer + estimator single `.fit` API preventing leakage choreography mistakes novice practitioners commit absent encapsulation scaffolding.

---

*End of report artifact — cite Hugging Face + Stanford lineage dataset attributions in bibliography instructor requests separately.*
