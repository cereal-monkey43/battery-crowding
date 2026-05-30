"""
Specialized tests for flexibility exhaustion detection.
Includes quantile regression, tail analysis, and cluster detection.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy import stats


def quantile_regression_exhaustion(
    df: pl.DataFrame,
    target: str = "spread_decay_1h",
    quantile: float = 0.75,
) -> Dict[str, Any]:
    """Quantile regression of spread decay on exhaustion score."""
    required = [target, "flexibility_exhaustion_score", "opportunity_score"]
    available = [c for c in required if c in df.columns]
    if len(available) < 2:
        return {"error": "insufficient_columns"}

    pdf = df.select(available).to_pandas().dropna()
    if len(pdf) < 50:
        return {"error": "insufficient_data"}

    y = pdf[target].values
    X = sm.add_constant(pdf[["flexibility_exhaustion_score", "opportunity_score"]].values)

    try:
        model = sm.QuantReg(y, X).fit(q=quantile)
        return {
            "quantile": quantile,
            "n_obs": len(pdf),
            "coef_exhaustion": float(model.params[1]),
            "pvalue_exhaustion": float(model.pvalues[1]),
            "coef_opportunity": float(model.params[2]),
            "pvalue_opportunity": float(model.pvalues[2]),
        }
    except Exception as e:
        return {"error": str(e)}


def tail_spread_analysis(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Analyze spread decay in the tail (top 10% exhaustion scores).
    Compare tail vs non-tail exhaustion intervals.
    """
    if "flexibility_exhaustion_score" not in df.columns or "spread_decay_1h" not in df.columns:
        return {}

    exhaust = df["flexibility_exhaustion_score"].to_numpy().astype(float)
    decay = df["spread_decay_1h"].to_numpy().astype(float)
    valid = ~(np.isnan(exhaust) | np.isnan(decay))

    q90 = np.nanquantile(exhaust[valid], 0.90)
    tail_mask = (exhaust >= q90) & valid
    non_tail_mask = (exhaust < q90) & valid

    tail_decay = decay[tail_mask]
    non_tail_decay = decay[non_tail_mask]

    if len(tail_decay) < 5 or len(non_tail_decay) < 5:
        return {"error": "insufficient_data"}

    ks_stat, ks_p = stats.ks_2samp(tail_decay, non_tail_decay)

    return {
        "exhaustion_threshold": float(q90),
        "tail_n": int(tail_mask.sum()),
        "tail_decay_mean": float(np.mean(tail_decay)),
        "tail_decay_p95": float(np.quantile(tail_decay, 0.95)),
        "non_tail_decay_mean": float(np.mean(non_tail_decay)),
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "pct_difference": float(
            (np.mean(tail_decay) - np.mean(non_tail_decay))
            / (abs(np.mean(non_tail_decay)) + 1e-9) * 100
        ),
    }


def detect_exhaustion_clusters(
    df: pl.DataFrame,
    threshold: float = 2.0,
    min_duration: int = 3,
) -> pl.DataFrame:
    """Identify contiguous exhaustion episodes above threshold."""
    if "flexibility_exhaustion_score" not in df.columns:
        return pl.DataFrame()

    exhaust = df["flexibility_exhaustion_score"].to_numpy().astype(float)
    above = (exhaust >= threshold).astype(int)

    episodes = []
    in_episode = False
    start_idx = 0

    for i, val in enumerate(above):
        if val == 1 and not in_episode:
            in_episode = True
            start_idx = i
        elif val == 0 and in_episode:
            duration = i - start_idx
            if duration >= min_duration:
                episodes.append({
                    "start_idx": start_idx,
                    "end_idx": i,
                    "duration_periods": duration,
                    "peak_exhaustion": float(np.max(exhaust[start_idx:i])),
                    "mean_exhaustion": float(np.mean(exhaust[start_idx:i])),
                })
            in_episode = False

    if not episodes:
        return pl.DataFrame()

    return pl.DataFrame(episodes)
