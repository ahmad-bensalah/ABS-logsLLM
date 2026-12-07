"""Turn LLM answers into labels and score them.

Kept free of torch and transformers so it can be unit-tested on any machine.
"""

import re

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

_LABEL_RE = re.compile(r"\b(normal|anomalous)\b", re.IGNORECASE)


def parse_prediction(text):
    """Return 1 for 'anomalous', 0 for 'normal', None if neither word appears.

    The first match wins, and case is ignored ('Anomalous' counts as 1).
    """
    match = _LABEL_RE.search(text)
    if match is None:
        return None
    return int(match.group(1).lower() == "anomalous")


def compute_metrics(gt, preds):
    """Score binary predictions, where 1 means anomalous.

    `preds` may hold None for unparseable answers; they count as normal (0),
    the same rule the original evaluation used, and are reported separately.
    """
    gt = np.asarray(gt, dtype=int)
    unparsed = sum(p is None for p in preds)
    preds = np.array([0 if p is None else p for p in preds], dtype=int)
    if gt.shape != preds.shape:
        raise ValueError(f"{len(gt)} labels but {len(preds)} predictions")

    return {
        "precision": float(precision_score(gt, preds, pos_label=1, zero_division=0)),
        "recall": float(recall_score(gt, preds, pos_label=1, zero_division=0)),
        "f1": float(f1_score(gt, preds, pos_label=1, zero_division=0)),
        "accuracy": float(accuracy_score(gt, preds)),
        "n_sequences": len(gt),
        "n_anomalous": int((gt == 1).sum()),
        "n_normal": int((gt == 0).sum()),
        "n_pred_anomalous": int((preds == 1).sum()),
        "n_pred_normal": int((preds == 0).sum()),
        "n_unparsed": unparsed,
    }
