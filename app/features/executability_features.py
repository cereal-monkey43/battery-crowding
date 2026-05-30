"""
Opportunity score, executability score, and convexity score.
These composite scores drive regime classification and model targets.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_zscore_np


def compute(df: pl.DataFrame) -> pl.DataFrame:
    n = len(df)

    def _get(col: str) -> np.ndarray:
        if col in df.columns:
            return df[col].to_numpy().astype(float)
        return np.zeros(n)

    abs_spread = _get("abs_spread")
    abs_cong = np.abs(_get("congestion_component"))
    price_vol = _get("price_volatility_24h")
    spike_freq = _get("spike_frequency_7d")
    neg_freq = _get("negative_price_frequency_7d")
    exec_flex = _get("executable_flexibility_score")
    flex_exhaust = _get("flexibility_exhaustion_score")
    cong_persist = _get("congestion_persistence_24h")
    cong_tail = _get("congestion_tail_ratio_7d")
    ramp = _get("net_load_ramp_1h")
    ren_over = _get("renewable_oversupply_score")
    spike_spike = _get("price_spike")

    # Use 7-day window for z-scores on scores
    w = max(96, min(2016, n // 4))

    def z(arr: np.ndarray) -> np.ndarray:
        return np.nan_to_num(rolling_zscore_np(arr, w))

    # Opportunity Score
    opportunity_score = (
        0.30 * z(abs_spread)
        + 0.25 * z(abs_cong)
        + 0.20 * z(price_vol)
        + 0.15 * z(spike_freq)
        + 0.10 * z(neg_freq)
    )

    # Spike clustering: rolling autocorrelation of price_spike
    spike_clustering = np.full(n, np.nan)
    w_clust = min(96, n // 2)
    for i in range(w_clust, n):
        window = spike_spike[i - w_clust : i]
        if np.std(window) > 1e-6:
            lag1 = np.corrcoef(window[:-1], window[1:])[0, 1]
            spike_clustering[i] = lag1
    spike_clustering = np.nan_to_num(spike_clustering, nan=0.0)

    # tail_price_sensitivity_to_ramp: rolling OLS beta top-decile ramp -> 95th pct LMP
    tail_ramp_sens = _rolling_tail_sensitivity(_get("net_load_ramp_1h"), _get("rt_lmp"), w)

    # tail_price_sensitivity_to_renewable_oversupply
    tail_ren_sens = _rolling_tail_sensitivity(ren_over, neg_freq + abs_cong, w)

    # Convexity Score
    convexity_score = (
        0.25 * z(tail_ramp_sens)
        + 0.20 * z(tail_ren_sens)
        + 0.20 * z(spike_clustering)
        + 0.20 * z(cong_tail)
        + 0.15 * z(cong_persist)
    )

    # Executability Score (needs model probs; use zeros until models run)
    prob_decay = np.zeros(n)
    prob_reversal = np.zeros(n)

    executability_score = (
        0.40 * opportunity_score
        - 0.25 * exec_flex
        - 0.25 * flex_exhaust
        - 0.05 * z(prob_decay)
        - 0.05 * z(prob_reversal)
    )

    df = df.with_columns([
        pl.Series("opportunity_score", opportunity_score),
        pl.Series("convexity_score", convexity_score),
        pl.Series("executability_score", executability_score),
        pl.Series("spike_clustering", spike_clustering),
        pl.Series("tail_price_sensitivity_to_ramp", tail_ramp_sens),
        pl.Series("tail_price_sensitivity_to_renewable_oversupply", tail_ren_sens),
    ])

    return df


def _rolling_tail_sensitivity(x: np.ndarray, y: np.ndarray, window: int) -> np.ndarray:
    """Rolling OLS beta between top-decile x values and corresponding y values."""
    result = np.zeros(len(x))
    for i in range(window, len(x)):
        x_w = x[i - window : i]
        y_w = y[i - window : i]
        thresh = np.nanquantile(x_w, 0.90)
        mask = x_w >= thresh
        if mask.sum() > 5:
            xm = x_w[mask]
            ym = y_w[mask]
            if np.std(xm) > 1e-6:
                result[i] = np.cov(xm, ym)[0, 1] / np.var(xm)
    return result
