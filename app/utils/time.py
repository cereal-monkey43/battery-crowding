from __future__ import annotations

from datetime import datetime, timezone
from typing import Tuple

import polars as pl


def utcnow() -> datetime:
    return datetime.now(tz=timezone.utc)


def freq_periods(freq_minutes: int) -> dict:
    """Return period counts for common rolling windows given data frequency."""
    return {
        "1h": 60 // freq_minutes,
        "3h": 180 // freq_minutes,
        "24h": 1440 // freq_minutes,
        "7d": 10080 // freq_minutes,
        "30d": 43200 // freq_minutes,
    }


def infer_freq_minutes(df: pl.DataFrame, ts_col: str = "timestamp_utc") -> int:
    """Infer data frequency in minutes from a sorted timestamp column."""
    if len(df) < 2:
        return 5
    diffs = (
        df.sort(ts_col)
        .select(pl.col(ts_col).diff().drop_nulls().dt.total_minutes())
        .to_series()
    )
    median_diff = int(diffs.median())
    if median_diff <= 5:
        return 5
    elif median_diff <= 15:
        return 15
    elif median_diff <= 60:
        return 60
    return 60


def date_range_chunks(
    start: str, end: str, chunk_days: int = 30
) -> list[Tuple[str, str]]:
    """Split a date range into chunks for paginated API calls."""
    import pandas as pd

    dates = pd.date_range(start=start, end=end, freq=f"{chunk_days}D")
    chunks = []
    for i in range(len(dates) - 1):
        chunks.append((str(dates[i].date()), str(dates[i + 1].date())))
    if dates[-1].date() < pd.Timestamp(end).date():
        chunks.append((str(dates[-1].date()), end))
    return chunks
