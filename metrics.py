"""Binary classification and ranking metrics implemented with NumPy."""

import numpy as np


def _validate_target(y_true, other):
    y_true, other = np.asarray(y_true), np.asarray(other)
    if y_true.ndim != 1 or other.ndim != 1 or len(y_true) != len(other) or not len(y_true):
        raise ValueError("Expected non-empty aligned one-dimensional arrays.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Expected a binary target.")
    return y_true, other


def classification_metrics(y_true, y_pred):
    y_true, y_pred = _validate_target(y_true, y_pred)
    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Expected binary predictions.")

    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(y_true),
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1, "balanced_accuracy": (recall + specificity) / 2,
    }


def ranking_curves(y_true, scores):
    """ROC and precision-recall curves; tied scores are processed together."""
    y_true, scores = _validate_target(y_true, scores)
    scores = scores.astype(float)
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    if not positives or not negatives:
        raise ValueError("Ranking evaluation requires both classes.")

    order = np.argsort(-scores, kind="stable")
    y_sorted, scores_sorted = y_true[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(scores_sorted) != 0), len(scores) - 1]
    tp = np.cumsum(y_sorted)[ends]
    fp = (ends + 1) - tp

    tpr = np.r_[0.0, tp / positives]
    fpr = np.r_[0.0, fp / negatives]
    precision = np.r_[1.0, tp / (tp + fp)]
    return fpr, tpr, precision


def ranking_metrics(y_true, probabilities):
    y_true, probabilities = _validate_target(y_true, probabilities)
    probabilities = probabilities.astype(float)
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Expected probabilities between 0 and 1.")

    fpr, tpr, precision = ranking_curves(y_true, probabilities)
    clipped = np.clip(probabilities, 1e-15, 1 - 1e-15)
    return {
        "roc_auc": float(np.trapezoid(tpr, fpr)),
        "average_precision": float(np.sum(np.diff(tpr) * precision[1:])),
        "log_loss": float(-np.mean(y_true * np.log(clipped) + (1-y_true) * np.log1p(-clipped))),
        "brier_score": float(np.mean((probabilities - y_true) ** 2)),
    }
