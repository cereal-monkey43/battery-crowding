from __future__ import annotations

import numpy as np
import polars as pl


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def rolling_zscore_np(arr: np.ndarray, window: int) -> np.ndarray:
    result = np.full_like(arr, np.nan, dtype=float)
    for i in range(window - 1, len(arr)):
        window_data = arr[i - window + 1 : i + 1]
        mu = np.nanmean(window_data)
        sigma = np.nanstd(window_data)
        result[i] = (arr[i] - mu) / sigma if sigma > 1e-9 else 0.0
    return result


def rolling_zscore_polars(
    df: pl.DataFrame, col: str, window: int, alias: str | None = None
) -> pl.Series:
    alias = alias or f"{col}_z"
    mean = df[col].rolling_mean(window_size=window)
    std = df[col].rolling_std(window_size=window)
    z = (df[col] - mean) / std.fill_nan(1e-9)
    return z.alias(alias)


def rolling_quantile_np(arr: np.ndarray, window: int, q: float) -> np.ndarray:
    result = np.full_like(arr, np.nan, dtype=float)
    for i in range(window - 1, len(arr)):
        result[i] = np.nanquantile(arr[i - window + 1 : i + 1], q)
    return result


def safe_divide(a: float | np.ndarray, b: float | np.ndarray, fill: float = 0.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(np.abs(b) > 1e-9, a / b, fill)
    return result


def winsorize(arr: np.ndarray, lower: float = 0.01, upper: float = 0.99) -> np.ndarray:
    lo, hi = np.nanquantile(arr, lower), np.nanquantile(arr, upper)
    return np.clip(arr, lo, hi)
