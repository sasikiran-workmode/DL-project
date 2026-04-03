"""Classification and temporal IoU metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def frame_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def iou_interval(a: tuple[float, float], b: tuple[float, float]) -> float:
    s1, e1 = a
    s2, e2 = b
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)
    if union <= 0:
        return 0.0
    return inter / union


def temporal_iou_sets(
    pred: list[tuple[float, float]],
    gt: list[tuple[float, float]],
) -> float:
    """Greedy match pred to gt by IoU; return mean IoU over matched pairs."""
    if not pred or not gt:
        return 0.0
    used_gt = set()
    ious: list[float] = []
    for ps, pe in sorted(pred, key=lambda x: x[0]):
        best = -1.0
        best_j = -1
        for j, (gs, ge) in enumerate(gt):
            if j in used_gt:
                continue
            iou = iou_interval((ps, pe), (gs, ge))
            if iou > best:
                best = iou
                best_j = j
        if best_j >= 0 and best > 0:
            used_gt.add(best_j)
            ious.append(best)
    if not ious:
        return 0.0
    return float(np.mean(ious))
