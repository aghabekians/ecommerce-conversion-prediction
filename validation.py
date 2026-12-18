"""Stratified splitting and training-only model selection."""

import numpy as np
import pandas as pd

from bernoulli_nb import BernoulliNB
from metrics import classification_metrics, ranking_metrics
from preprocessing import TARGET, VisitorPreprocessor


ALPHAS = (0.01, 0.1, 1.0, 5.0)
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def stratified_split(y, test_size=0.2, seed=0):
    """Return row indices, keeping the original class-wise floor convention."""
    y = np.asarray(y)
    if not 0 < test_size < 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both classes and test_size in (0, 1).")

    rng = np.random.default_rng(seed)
    test_indices = []
    for c in (0, 1):
        indices = rng.permutation(np.flatnonzero(y == c))
        count = int(len(indices) * test_size)
        if count < 1 or count >= len(indices):
            raise ValueError("Too few observations for a stratified holdout.")
        test_indices.extend(indices[:count])

    test_indices = np.sort(test_indices)
    train_indices = np.setdiff1d(np.arange(len(y)), test_indices)
    return train_indices, test_indices


def stratified_folds(y, n_splits=5, seed=0):
    """Return folds with each row appearing once in validation."""
    y = np.asarray(y)
    if n_splits < 2 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected at least two splits and both classes.")

    rng = np.random.default_rng(seed)
    class_folds = []
    for c in (0, 1):
        indices = rng.permutation(np.flatnonzero(y == c))
        if len(indices) < n_splits:
            raise ValueError("Every class must have at least n_splits observations.")
        class_folds.append(np.array_split(indices, n_splits))

    for fold in range(n_splits):
        validation = np.sort(np.concatenate([groups[fold] for groups in class_folds]))
        train = np.setdiff1d(np.arange(len(y)), validation)
        yield train, validation


def select_model(train, seed=0, alphas=ALPHAS):
    """Fit preprocessing inside each fold; select alpha then threshold from training OOF scores."""
    y = train[TARGET].to_numpy()
    oof = {alpha: np.full(len(y), np.nan) for alpha in alphas}
    fold_rows = []

    for fold, (fit_idx, val_idx) in enumerate(stratified_folds(y, seed=seed), start=1):
        prep = VisitorPreprocessor()
        X_fit = prep.fit_transform(train.iloc[fit_idx]).to_numpy()
        X_val = prep.transform(train.iloc[val_idx]).to_numpy()

        for alpha in alphas:
            model = BernoulliNB(alpha).fit(X_fit, y[fit_idx])
            scores = model.predict_proba(X_val)[:, 1]
            oof[alpha][val_idx] = scores
            m = classification_metrics(y[val_idx], (scores >= 0.5).astype(int))
            r = ranking_metrics(y[val_idx], scores)
            fold_rows.append({
                "alpha": alpha, "fold": fold,
                "fit_rows": len(fit_idx), "validation_rows": len(val_idx),
                "accuracy": m["accuracy"], "f1_at_0_5": m["f1"],
                "roc_auc": r["roc_auc"], "average_precision": r["average_precision"],
            })

    if any(np.isnan(scores).any() for scores in oof.values()):
        raise RuntimeError("Incomplete out-of-fold predictions.")

    folds = pd.DataFrame(fold_rows)
    alpha_summary = folds.groupby("alpha", as_index=False).agg(
        mean_roc_auc=("roc_auc", "mean"),
        std_roc_auc=("roc_auc", lambda values: values.std(ddof=0)),
        mean_accuracy=("accuracy", "mean"),
        mean_f1_at_0_5=("f1_at_0_5", "mean"),
        mean_average_precision=("average_precision", "mean"),
    )

    # Highest mean fold AUC; in an exact tie prefer the smaller alpha.
    best_alpha = float(alpha_summary.sort_values(
        ["mean_roc_auc", "alpha"], ascending=[False, True]
    ).iloc[0]["alpha"])
    scores = oof[best_alpha]

    threshold_rows = []
    for threshold in THRESHOLDS:
        m = classification_metrics(y, (scores >= threshold).astype(int))
        threshold_rows.append({"threshold": threshold, **m})
    threshold_results = pd.DataFrame(threshold_rows)

    # Choose F1 using only OOF training predictions; ties favor proximity to 0.5.
    best = max(threshold_rows, key=lambda row: (
        row["f1"], -abs(row["threshold"] - 0.5), row["threshold"]
    ))
    return best_alpha, float(best["threshold"]), folds, alpha_summary, threshold_results, scores
