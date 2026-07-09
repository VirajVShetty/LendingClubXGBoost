# Lending Club Charge-Off Prediction with XGBoost + Reject Inference

Predicts whether a funded loan will charge off, using both the **accepted**
(funded, known-outcome) and **rejected** (declined, no-outcome) Lending Club
applications via reject inference — a technique used in credit scoring to
correct for the fact that a model trained only on accepted loans has never
seen the population that was actually most likely to default.

## Dataset

https://www.kaggle.com/datasets/wordsforthewise/lending-club

- `accepted_2007_to_2018Q4.csv.gz` — ~2.3M funded loans, full underwriting +
  performance data, target = `loan_status`
- `rejected_2007_to_2018Q4.csv.gz` — ~27M declined applications, only the
  handful of fields known *before* a decision (amount requested, a FICO-like
  risk score, DTI, state, employment length)

## Why reject inference

A model trained only on accepted loans is trained on a population that
already passed underwriting — it never sees what the riskiest applicants
(the rejected ones) actually look like. That biases the model's view of risk
across the full "through-the-door" population. Reject inference brings the
rejected population back into training as inferred (not observed) outcomes,
which is exactly what a real originations model risk review would expect
to see addressed.

## Method: fuzzy augmentation

1. Train a lightweight **KGB (known good/bad) baseline model** on accepted
   loans, using only the features that also exist for rejects (loan amount,
   FICO/risk score, DTI, employment length, state, zip3).
2. Score every rejected applicant with the KGB model → `p_bad`.
3. Split each rejected applicant into two weighted training rows: a "good"
   copy weighted `1 - p_bad` and a "bad" copy weighted `p_bad`, instead of
   hard-assigning a single inferred label.
4. Scale total reject weight down (default 30%) relative to the accepted
   population — inferred outcomes shouldn't outweigh real ones.
5. Combine with accepted training data and train the final XGBoost model
   with `sample_weight`.

This is the simplest reject-inference method (vs. parceling or score-based
extrapolation) and is called out as a simplification in the notebook —
production credit models often use more sophisticated variants.

**The held-out test set is 100% real accepted loans with known outcomes.**
Reject inference is never used to build or touch it.

## Pipeline

```
notebooks/
├── 01_download_data.ipynb              # pull both files from Kaggle
├── 02_clean_and_align.ipynb            # clean accepted, align rejected to a shared schema
├── 03_reject_inference_and_train.ipynb # KGB model, fuzzy augmentation, stratified k-fold CV, segment analysis, final fit
└── 04_evaluate_model.ipynb             # confusion matrix, ROC-AUC, KS statistic
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Kaggle API credentials: place `kaggle.json` at `~/.kaggle/kaggle.json`
(Kaggle account → Account → Create New API Token), then
`chmod 600 ~/.kaggle/kaggle.json`.

## Memory note (MacBook Air)

The rejected file has ~27M rows. `02_clean_and_align.ipynb` reads it in
chunks and samples a configurable fraction (`REJECT_SAMPLE_FRAC`, default
0.25) — lower it if you're on 8-16GB RAM. The accepted file is narrowed to
relevant columns via `usecols` and is manageable in full.

## Run order

Run notebooks 1 → 4 in sequence. Each reads from and writes to `data/` and
`models/`, so later notebooks depend on earlier ones having run once.

## Evaluation metrics

- **ROC-AUC** — overall rank-ordering ability
- **KS statistic** — max separation between cumulative good/bad score
  distributions; the standard credit-scoring benchmark alongside AUC (KS
  > 40 strong, 20-40 workable, < 20 weak)
- **Confusion matrix** — at both the default 0.5 threshold and the
  KS-optimal threshold, since charge-off rates are well under 50% and a
  real deployment threshold would be chosen by business criteria (target
  approval rate, expected loss), not 0.5

## Segment analysis

`03_reject_inference_and_train.ipynb` scores the held-out test set by loan
grade, DTI bracket, and FICO bracket to show where the model is strongest
and weakest — the kind of sub-population breakdown a model risk review
looks for.

<!---
## Extensions

- Swap fuzzy augmentation for **parceling** or **score-based extrapolation**
  reject inference for a more rigorous treatment
- Add SHAP values for per-prediction explainability (important for adverse
  action / reg compliance in real credit models)
- Add population stability index (PSI) monitoring between accepted and
  reject-inferred score distributions over time
- Wrap the final model in a small scoring API
-->
