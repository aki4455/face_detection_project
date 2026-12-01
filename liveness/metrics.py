"""Liveness metrics.

The model's score is the probability that the face is REAL (a live person). A face is
accepted as REAL when score >= threshold.

  APCER  Attack Presentation Classification Error Rate: share of FAKES accepted as REAL
         (a print / screen / replay gets through: the dangerous mistake for a bank)
  BPCER  Bona fide Presentation Classification Error Rate: share of REAL people rejected
         as FAKE (an annoyed customer who has to try again)
  ACER   the average of the two (ISO/IEC 30107-3 terminology)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def error_rates(scores: np.ndarray, live: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    scores, live = np.asarray(scores, dtype=np.float64), np.asarray(live).astype(bool)
    accepted = scores >= threshold
    fake = ~live
    apcer = float(accepted[fake].mean()) if fake.any() else float("nan")
    bpcer = float((~accepted[live]).mean()) if live.any() else float("nan")
    return {"apcer": apcer, "bpcer": bpcer, "acer": (apcer + bpcer) / 2,
            "acc": float((accepted == live).mean()) if len(live) else float("nan")}


def auc(scores: np.ndarray, live: np.ndarray) -> float:
    """Area under the ROC curve: 1.0 = some threshold separates REAL and FAKE perfectly."""
    live = np.asarray(live).astype(int)
    if live.min() == live.max():
        return float("nan")
    return float(roc_auc_score(live, scores))


def balanced_bce(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Binary cross-entropy averaged per class, then over the two classes, so the usual
    surplus of fake frames does not dominate the validation loss."""
    losses = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction="none")
    per_class = [losses[targets == c].mean() for c in (0, 1) if (targets == c).any()]
    return float(torch.stack(per_class).mean())


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
