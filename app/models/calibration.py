"""Model calibration utilities."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
import polars as pl


def calibration_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> pl.DataFrame:
    """Compute calibration curve data for a binary classifier."""
    valid = ~(np.isnan(y_true) | np.isnan(y_prob))
    y_true, y_prob = y_true[valid], y_prob[valid]

    fraction_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
    brier = np.mean((y_prob - y_true) ** 2)

    return pl.DataFrame({
        "mean_predicted_prob": mean_pred.tolist(),
        "fraction_positive": fraction_pos.tolist(),
        "brier_score": [brier] * len(mean_pred),
    })


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        frac = mask.sum() / n
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += frac * abs(acc - conf)
    return float(ece)
