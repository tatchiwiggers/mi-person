# mi-person: sentiment and emotion detection

[![CI](https://github.com/tatchiwiggers/mi-person/actions/workflows/ci.yml/badge.svg)](https://github.com/tatchiwiggers/mi-person/actions/workflows/ci.yml)

Paste a short English text and get back two things:

- **Sentiment:** positive, negative or neutral, with probabilities.
- **Emotions:** which of 27 emotions it expresses, such as gratitude, annoyance, surprise or nervousness. A text can have several.

There is also a **batch mode**: upload a CSV of comments or reviews and download it back with a sentiment and emotions for each row.

The app is built with Streamlit. The models are trained on Google's **GoEmotions** dataset and evaluated honestly on its held-out test set, against a standard baseline and a published one.

## Results

All numbers come from the GoEmotions test split. It was never used for training or tuning, and was scored once. The full report is in [reports/metrics.json](reports/metrics.json).

### Sentiment (3 classes)

| | Accuracy | Macro F1 | Macro F1, 95% interval |
|---|---|---|---|
| **This model** | **0.700** | **0.690** | 0.677 to 0.703 |
| VADER (standard rule-based tool) | 0.647 | 0.622 | 0.608 to 0.637 |

The model beats VADER by **0.050 to 0.086 macro F1** (paired bootstrap, 1,000 resamples of the test set, 95% interval). The biggest gain is on neutral texts: VADER labels only 41% of them as neutral, while the model gets 71% right.

### Emotions (27 emotions + neutral, multi-label)

| | Macro F1 |
|---|---|
| **This model** | **0.457** (95% interval 0.434 to 0.476) |
| Fine-tuned BERT, as reported in the GoEmotions paper | 0.46 |

The published BERT baseline falls inside this model's interval. This model is a few megabytes and runs on a CPU in milliseconds. The comparison is between two whole systems, not two architectures: this model tunes a cut-off per emotion, while the paper used a single shared cut-off. Scores per emotion range from 0.91 (gratitude) down to 0.14 (relief, a rare label).

## How it works

**Data.** [GoEmotions](https://github.com/google-research/google-research/tree/master/goemotions) (Demszky et al., 2020) is 54k Reddit comments (the "simplified" release) labelled by crowd raters with 27 emotions or neutral. The official splits are used: 43,410 train, 5,426 validation and 5,427 test.

**Sentiment labels** come from the dataset authors' own grouping of emotions into positive, negative and ambiguous:
- A comment is *positive* if it has a positive emotion and no negative one, and *negative* the other way round.
- It is *neutral* if its only label is neutral.
- Comments that mix positive and negative emotions are left out of the sentiment task, because they have no single right answer. That is about 11% of comments.

**Models.** Both use TF-IDF features (words and word pairs) and logistic regression with balanced class weights:
- **Sentiment:** one 3-class classifier.
- **Emotions:** one binary classifier per emotion. Each emotion gets its own decision cut-off, chosen to maximise its F1 on the validation split. That matters because rare emotions need lower or higher cut-offs than common ones.

**Evaluation.**
- Regularisation strength and cut-offs are chosen on validation only.
- The test split is scored once.
- The 95% intervals come from bootstrap resampling of the test set. For the model-vs-VADER gap, both are scored on the same resampled texts each round, which makes it a paired comparison.

**Limits.**
- The model is trained on informal English Reddit text from 2005–2019. Other domains and languages will score lower.
- A bag-of-words model misses sarcasm and long-range negation.
- Raters often disagreed, so some "errors" are genuinely ambiguous texts.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

streamlit run streamlit_app.py     # the app, at http://localhost:8501
python -m pytest                   # 24 tests: labels, data, predictions, app pages
python -m mi_person.train          # retrain (~5 min on 4 CPUs): rewrites models/ and reports/metrics.json
```

The trained models are committed in `models/` (about 8 MB), so the app runs without retraining. Training downloads the dataset from Hugging Face into `data/raw/`, which is git-ignored.

**Deploy:** on [Streamlit Community Cloud](https://streamlit.io/cloud), point a new app at this repo with `streamlit_app.py` as the main file and Python 3.12. No secrets are needed.

## Project layout

```
mi_person/
  labels.py     emotion names and the sentiment grouping
  data.py       downloads and loads the GoEmotions splits
  train.py      training, threshold tuning, evaluation, bootstrap intervals
  predict.py    loads the models; analyze() for one text, predict_batch() for many
  ui.py         shared colours and chart styling for the app
views/          the three app pages: analyze, batch CSV, how it works
models/         trained models (joblib)
reports/        metrics.json, written by train.py
tests/          pytest suite, run by GitHub Actions on every push and pull request
```

## Credits

Originally a 4-person Le Wagon team project (2022) with Carlos Lima, Luiza Rosalba and Thaís Carreira; modernized and maintained by Tabatha Wiggers (2026). The original version is preserved in the git history.

Dataset: Demszky, D. et al. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* ACL 2020.
