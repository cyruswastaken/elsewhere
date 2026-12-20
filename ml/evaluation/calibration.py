"""Is the model's confidence trustworthy?

A predicted probability is *calibrated* if, among all predictions made with
confidence ~0.7, about 70% turn out correct. Neural classifiers are usually
over-confident. Two tools here:

* `fit_temperature`: temperature scaling (Guo et al., 2017). Divide every logit
  by one scalar T > 0, chosen to minimise negative log-likelihood on validation
  data. It changes how peaked the probabilities are, never which class wins,
  so accuracy is untouched.
* `reliability_table` / `expected_calibration_error`: bin predictions by
  confidence and compare mean confidence with the observed hit rate.
"""

from __future__ import annotations


import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def nll_at_temperature(logits: torch.Tensor, labels: torch.Tensor, temperature: float, batch: int = 4096) -> float:
    """Mean negative log-likelihood of the true class with logits / T."""
    total = 0.0
    for s in range(0, len(logits), batch):
        lp = (logits[s:s + batch].float() / temperature).log_softmax(dim=1)
        total += -lp.gather(1, labels[s:s + batch, None]).sum().item()
    return total / len(logits)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor,
                    grid: np.ndarray | None = None) -> tuple[float, dict[float, float]]:
    """Grid search over T on a log scale, then refine around the best value.

    One parameter, so a search is simpler and more robust than gradient steps.
    Returns (best T, {T: NLL} for every value tried).
    """
    grid = np.exp(np.linspace(np.log(0.25), np.log(4.0), 33)) if grid is None else grid
    scores = {float(t): nll_at_temperature(logits, labels, float(t)) for t in grid}
    best = min(scores, key=scores.get)
    for t in np.linspace(best * 0.92, best * 1.08, 9):
        scores[float(t)] = nll_at_temperature(logits, labels, float(t))
    return min(scores, key=scores.get), scores


def reliability_table(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Equal-width confidence bins: count, mean confidence and observed accuracy per bin."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        m = b == i
        rows.append({"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "count": int(m.sum()),
                     "share": float(m.mean()),
                     "mean_confidence": float(confidence[m].mean()) if m.any() else np.nan,
                     "accuracy": float(correct[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Weighted mean |accuracy - confidence| over bins (0 = perfectly calibrated)."""
    t = reliability_table(confidence, correct, n_bins)
    t = t[t["count"] > 0]
    return float((t["share"] * (t["accuracy"] - t["mean_confidence"]).abs()).sum())


def selective_accuracy(confidence: np.ndarray, correct: np.ndarray,
                       quantiles: np.ndarray | None = None) -> pd.DataFrame:
    """Answer only the most confident fraction of images: how accurate are those?

    This is how a confidence score is used in practice, e.g. the app can show a
    "low confidence" warning below some threshold.
    """
    quantiles = np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.1]) if quantiles is None else quantiles
    order = np.argsort(-np.asarray(confidence))
    correct = np.asarray(correct, dtype=float)[order]
    conf = np.asarray(confidence)[order]
    rows = []
    for q in quantiles:
        n = max(1, int(round(q * len(order))))
        rows.append({"answered": q, "threshold": float(conf[n - 1]), "accuracy": float(correct[:n].mean())})
    return pd.DataFrame(rows)


