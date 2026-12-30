import numpy as np


def macro_scores(y, pred, n_classes):
    """Macro-averaged precision, recall and F1."""
    scores = []
    for c in range(n_classes):
        if not (y == c).any():
            continue
        tp = ((pred == c) & (y == c)).sum()
        precision = tp / max((pred == c).sum(), 1)
        recall = tp / (y == c).sum()
        scores.append((precision, recall, 2 * precision * recall / max(precision + recall, 1e-9)))
    return [float(v) for v in np.mean(scores, axis=0)]