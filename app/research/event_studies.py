"""Event study analysis around flexibility exhaustion episodes."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import polars as pl


def event_windows(
    df: pl.DataFrame,
    trigger_col: str,
    trigger_threshold: float,
    window_before: int = 12,
    window_after: int = 24,
) -> Dict[str, np.ndarray]:
    """
    Extract event windows around trigger exceedances.
    Returns arrays of shape (n_events, window_before + window_after).
    """
    if trigger_col not in df.columns:
        return {}

    trigger = df[trigger_col].to_numpy().astype(float)
    events_idx = np.where(trigger >= trigger_threshold)[0]

    # Exclude events too close to edges
    events_idx = events_idx[
        (events_idx >= window_before) & (events_idx <= len(trigger) - window_after - 1)
    ]

    if len(events_idx) == 0:
        return {}

    metric_cols = ["abs_spread", "da_rt_spread", "price_volatility_24h",
                   "flexibility_exhaustion_score", "opportunity_score"]
    available = [c for c in metric_cols if c in df.columns]

    result = {}
    for col in available:
        vals = df[col].to_numpy().astype(float)
        windows = np.array([
            vals[idx - window_before : idx + window_after]
            for idx in events_idx
            if len(vals[idx - window_before : idx + window_after]) == window_before + window_after
        ])
        if len(windows) > 0:
            result[col] = windows

    return result


def compute_event_stats(windows: Dict[str, np.ndarray]) -> Dict[str, Dict]:
    stats = {}
    for col, arr in windows.items():
        if len(arr) == 0:
            continue
        stats[col] = {
            "mean": arr.mean(axis=0).tolist(),
            "std": arr.std(axis=0).tolist(),
            "median": np.median(arr, axis=0).tolist(),
            "q25": np.quantile(arr, 0.25, axis=0).tolist(),
            "q75": np.quantile(arr, 0.75, axis=0).tolist(),
            "n_events": len(arr),
        }
    return stats
