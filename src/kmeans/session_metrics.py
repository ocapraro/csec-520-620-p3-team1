"""Ranking metrics: ceil budgets, deterministic ties, explicit undefined values."""
import hashlib
import math
import numpy as np
from sklearn.metrics import (auc, average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_recall_fscore_support,
                             accuracy_score)


def tie_keys(ids, seed=42):
    return np.array([hashlib.sha256(f'{seed}:{x}'.encode()).hexdigest() for x in ids])


def ranked_indices(scores, ids, seed=42):
    return np.lexsort((tie_keys(ids, seed), -np.asarray(scores)))


def pr_metrics(y, scores):
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        return {'pr_auc_trapezoidal': None, 'average_precision': None}
    p, r, _ = precision_recall_curve(y, scores)
    return {'pr_auc_trapezoidal': float(auc(r, p)),
            'average_precision': float(average_precision_score(y, scores))}


def metric_values(y, scores, ids, novelty, budgets=(0.005, 0.01), seed=42):
    y, scores, novelty = np.asarray(y, int), np.asarray(scores, float), np.asarray(novelty, float)
    if not len(y) or not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError('Metrics require nonempty verified binary labels and finite scores.')
    result = pr_metrics(y, scores)
    order = ranked_indices(scores, ids, seed)
    for budget in budgets:
        if not 0 < budget <= 1:
            raise ValueError('Budgets must be fractions in (0,1].')
        tag = f'{100 * budget:g}pct'
        k = math.ceil(budget * len(y)); top = order[:k]
        tp = int(y[top].sum())
        result[f'precision_at_{tag}'] = tp / k
        result[f'recall_at_{tag}'] = tp / int(y.sum()) if y.sum() else None
        # Suspicious events are not benign-novel; unknown novelty among benign alerts remains unknown.
        nov = np.where(y[top] == 1, 0.0, novelty[top])
        result[f'benign_novel_share_at_{tag}'] = float(np.mean(nov)) if np.isfinite(nov).all() else None
    return result


def classified_metrics(y, predicted):
    p, r, f, support = precision_recall_fscore_support(y, predicted, labels=[0, 1], zero_division=np.nan)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    def clean(x):
        return float(x) if np.isfinite(x) else None
    return {'accuracy': float(accuracy_score(y, predicted)),
            'macro_f1': clean(np.nanmean(f)),
            'per_class': {str(i): {'precision': clean(p[i]), 'recall': clean(r[i]), 'f1': clean(f[i]), 'support': int(support[i])} for i in [0, 1]},
            'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]],
            'false_positive_rate': int(fp) / (int(tn) + int(fp)) if tn + fp else None,
            'undefined_policy': 'null; macro_f1 averages defined class F1 values'}
