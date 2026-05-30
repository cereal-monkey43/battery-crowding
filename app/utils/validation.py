from __future__ import annotations

from typing import List

import polars as pl


def require_columns(df: pl.DataFrame, cols: List[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame missing required columns: {missing}")


def validate_timestamp_monotonic(df: pl.DataFrame, ts_col: str = "timestamp_utc") -> bool:
    diffs = df.sort(ts_col).select(pl.col(ts_col).diff().drop_nulls().dt.total_seconds()).to_series()
    return bool((diffs >= 0).all())


def assert_no_future_timestamps(df: pl.DataFrame, ts_col: str = "timestamp_utc") -> None:
    from app.utils.time import utcnow
    import pandas as pd
    now = pd.Timestamp.utcnow()
    max_ts = df[ts_col].max()
    if max_ts is not None and pd.Timestamp(max_ts) > now:
        raise ValueError(f"Future timestamps detected: max={max_ts}")
