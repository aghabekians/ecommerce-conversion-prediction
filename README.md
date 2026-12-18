# E-commerce Conversion Prediction

A binary classification project that predicts whether an e-commerce visitor will convert, based on browsing behavior and session characteristics. The classifier is a **Bernoulli Naive Bayes model implemented from scratch with NumPy**.

Originally developed as a university machine learning lab, this version includes leakage-free preprocessing, stratified cross-validation, decision threshold selection, and a reproducible evaluation on a held-out test set.

## Results

With a fixed random seed of 0, the model achieves a test ROC AUC of **0.777** and average precision of **0.674**. The majority-class baseline is 67.09% accuracy.

| Test metric | Majority baseline | Threshold 0.50 | Selected threshold 0.35 |
| --- | ---: | ---: | ---: |
| Accuracy | 67.09% | 74.68% | 71.90% |
| Balanced accuracy | 0.500 | 0.686 | 0.689 |
| Precision | 0.000 | 0.647 | 0.569 |
| Recall | 0.000 | 0.508 | 0.600 |
| Specificity | 1.000 | 0.864 | 0.777 |
| F1 score | 0.000 | 0.569 | 0.584 |

The threshold of 0.35 was selected by maximizing F1 on training out-of-fold predictions, not on the test set. On the test set, it identifies 12 additional converting visitors while producing 23 additional false positives. The default threshold has higher accuracy and precision; the selected threshold has higher recall and F1. The preferred trade-off depends on how predictions will be used.

![ROC and precision-recall curves on the held-out test set](./results/ranking_curves.png)

![Confusion matrices at the default and training-selected decision thresholds](./results/confusion_matrices.png)

Other test metrics: log loss = 0.533, Brier score = 0.175. These are model scores, not evidence of calibrated conversion probabilities.

## Dataset

The included [raw CSV](./data/visitors_raw.csv) contains synthetic educational data from the original lab, not real customer records.

| Attribute | Value |
| --- | ---: |
| Raw records | 2,060 |
| Exact duplicate records removed | 60 |
| Missing or invalid targets removed | 20 |
| Eligible records | 1,980 |
| Non-conversions | 1,326 (67.0%) |
| Conversions | 654 (33.0%) |
| Training records | 1,585 |
| Test records | 395 |

There are nine binary behavioral inputs and three numerical inputs:

| Feature | Meaning |
| --- | --- |
| `visited_pricing` | Visited the pricing page |
| `added_to_cart` | Added an item to the cart |
| `watched_video` | Watched a video |
| `read_reviews` | Read reviews |
| `opened_email` | Opened an email |
| `returning_visitor` | Returning visitor |
| `used_search` | Used site search |
| `clicked_ad` | Clicked an advertisement |
| `mobile_device` | Used a mobile device |
| `session_duration_min` | Session duration in minutes |
| `pages_viewed` | Number of pages visited |
| `age` | Visitor age |
| `converted` | Target: conversion (1) or no conversion (0) |

## Methodology

### 1. Data validation and splitting

Normalize binary values, parse numerical data, mark invalid values as missing, remove duplicate records, and exclude rows without a valid target. Canonically equivalent rows are also deduplicated before splitting. Conflicting labels for identical raw feature profiles are rejected rather than split independently.

Split the eligible data into approximately 80% training and 20% testing using a stratified, reproducible split (seed 0). Per-class test counts are rounded down, yielding 395 test rows. No learned preprocessing statistic is computed from the test set.

### 2. Train-fitted preprocessing

- Normalize recognized binary labels (Yes/No, True/False, 1/0).
- Replace invalid or missing feature values with statistics from the fitting partition: modes for binary features, medians for numerical features.
- Cap unusually large session durations and page counts at the training third quartile plus three interquartile ranges; round age and page counts to integers.
- Convert the three numerical features into binary indicators using the training medians.

The final model uses these numerical thresholds:

| Derived feature | Rule |
| --- | --- |
| `long_session` | Session duration > 6.13 minutes |
| `many_pages` | Pages viewed > 5 |
| `age_above_median` | Age > 34 |

During cross-validation, fitting and applying these operations happens separately inside each fold. After model selection, the preprocessor and model are refitted using the entire training partition, with their parameters frozen for the test set and new inputs.

### 3. Bernoulli Naive Bayes

For each class c and binary feature j, the smoothed conditional probability is estimated as:

$$
\theta_{cj} = \frac{N_{cj}+\alpha}{N_c+2\alpha}
$$

Here, N_c is the number of training observations in class c, N_cj counts the observations with feature j equal to 1, and alpha is the additive smoothing parameter.

The class score incorporates both present and absent features:

$$
\log P(c) + \sum_j \left[x_j\log\theta_{cj} + (1-x_j)\log(1-\theta_{cj})\right]
$$

The implementation normalizes log-space scores into probabilities to avoid numerical underflow. Scikit-learn is used only as an independent implementation check, not as the project's classifier. On the test set it agrees with the NumPy implementation on all predictions at threshold 0.50; the maximum probability difference is approximately 1.4e-15.

### 4. Training-only model selection

Use five stratified folds within the training partition:

1. Evaluate smoothing values 0.01, 0.1, 1 and 5 using mean validation ROC AUC.
2. Select alpha = 0.01 (mean ROC AUC = 0.782 ± 0.027, fold standard deviation).
3. Use the selected model's out-of-fold scores to compare thresholds from 0.05 to 0.95 in steps of 0.05.
4. Select threshold = 0.35 by maximizing F1 (training out-of-fold F1 = 0.634).
5. Refit on the full training set, then evaluate both the conventional and preselected thresholds on the held-out test set.

The difference between the smoothing candidates is very small; the result does not establish that 0.01 is generally superior to the other values. The out-of-fold selection scores are used for tuning rather than as an independent estimate of final performance.

![Cross-validation smoothing comparison and out-of-fold threshold selection](./results/model_selection.png)

## Learned feature probabilities

The strongest positive conditional likelihood ratios for the presence of a feature are adding an item to the cart (approximately 3.19) and visiting the pricing page (approximately 2.11). These associations are specific to the training data and should not be interpreted as causal effects.

![Learned conditional feature probabilities for conversion and no conversion](./results/feature_probabilities.png)

## Getting started

Python 3.12 was used for development and testing.

```bash
python -m venv .venv
```

Activate the virtual environment.

Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies and reproduce the results:

```bash
pip install -r requirements.txt
python main.py
```

The default run regenerates the included plots, evaluation tables, and fitted parameters in `results/`. To preserve the committed reference results while experimenting:

```bash
python main.py --seed 7 --output-dir experiments/seed7
```

### Predict new visitors

The trained preprocessor and model are saved as JSON files. No retraining is needed to score new raw visitor profiles.

```bash
python predict.py --input data/new_visitors.csv
```

Predictions are saved to `experiments/predictions.csv` by default. To use a different model run or output path:

```bash
python predict.py --input data/new_visitors.csv --model-dir experiments/seed7 --output experiments/seed7_predictions.csv
```

Inputs must contain the 12 raw feature columns from the dataset table; the target column is not required for prediction. Missing feature values are handled using the saved training statistics. The four bundled example visitors are illustrative and do not have known outcomes.

### Run tests

```bash
python -m unittest discover -s tests -v
```

The 17 tests cover numerical agreement with scikit-learn, input validation, metric calculations, stratified splitting, fold-specific preprocessing, serialization, held-out metrics, and predictions from saved parameters. A GitHub Actions workflow is included.

## Repository structure

```text
ecommerce-conversion-prediction/
├── .github/workflows/tests.yml
├── data/
│   ├── visitors_raw.csv
│   └── new_visitors.csv
├── results/
│   ├── metrics.json
│   ├── preprocessing.json
│   ├── model_parameters.json
│   ├── ... (CSV tables and PNG figures)
├── tests/
│   └── test_pipeline.py
├── bernoulli_nb.py
├── preprocessing.py
├── validation.py
├── metrics.py
├── visualization.py
├── predict.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

The [metrics](./results/metrics.json), [data audit](./results/data_audit.json), [split manifest](./results/split_manifest.csv), [fold results](./results/cv_folds.csv), [alpha comparison](./results/alpha_selection.csv), [threshold comparison](./results/threshold_selection.csv), [test predictions](./results/test_predictions.csv), and [example predictions](./results/new_visitor_predictions.csv) are included for inspection and reproducibility. Row IDs refer to the validated, deduplicated table rather than the original CSV line numbers.

## Limitations

- The dataset is synthetic; performance should not be generalized to real e-commerce traffic.
- Bernoulli Naive Bayes assumes features are conditionally independent given the class. Related browsing actions may violate that assumption.
- Median binarization discards information from continuous inputs.
- Model probabilities are not independently calibrated.
- The dataset lacks visitor identifiers and timestamps. After removing duplicates, the experiment uses a row-level split; it cannot verify visitor-level independence or performance on future traffic.
- Behavioral inputs must be available before the conversion outcome is observed in any real deployment. The data does not establish their timing.
- Threshold selection uses F1, not a measured business cost or benefit. A production decision threshold would require independent validation and a business objective.

## Background

This is a refactored educational machine learning project. The original lab's data and Bernoulli Naive Bayes approach are retained. The main methodological change is that imputation, outlier capping, binarization, smoothing selection and threshold selection no longer use information from the held-out test set.
