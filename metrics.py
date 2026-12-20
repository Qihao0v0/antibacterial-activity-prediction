"""Classification metrics shared by training and evaluation."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

METRIC_NAMES = ("auprc", "auroc", "f1", "precision_at10", "recall_at10")


def score(y_true, probability, top_fraction):
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if y_true.ndim != 1 or probability.shape != y_true.shape:
        raise ValueError("Labels and probabilities must be one-dimensional and aligned")
    if not np.isfinite(probability).all() or not ((0 <= probability) & (probability <= 1)).all():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    if len(np.unique(y_true)) < 2:
        raise ValueError("Both classes are required for classification metrics")

    k = max(1, int(np.ceil(len(y_true) * top_fraction)))
    top = np.argsort(-probability, kind="mergesort")[:k]
    true_positives = int(y_true[top].sum())
    positives = int(y_true.sum())
    return {
        "auprc": float(average_precision_score(y_true, probability)),
        "auroc": float(roc_auc_score(y_true, probability)),
        "f1": float(f1_score(y_true, probability >= 0.5, zero_division=0)),
        "precision_at10": true_positives / k,
        "recall_at10": true_positives / positives,
    }
