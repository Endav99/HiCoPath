import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    pred = probs.argmax(axis=1)
    acc = accuracy_score(y_true, pred)
    if probs.shape[1] == 2:
        auc = roc_auc_score(y_true, probs[:, 1])
    else:
        auc = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    return {"acc": float(acc), "auc": float(auc)}
