from __future__ import annotations

import numpy as np
import polars as pl
from fastapi import APIRouter, HTTPException

from app.features.regime_features import REGIME_NAMES
from app.utils.config import settings

router = APIRouter()


def _load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    if not p.exists():
        return pl.DataFrame()
    return pl.read_parquet(p)


@router.get("/latest")
async def regimes_latest():
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data")

    latest_ts = df["timestamp_utc"].max()
    df = df.filter(pl.col("timestamp_utc") == latest_ts)

    if "regime" not in df.columns:
        raise HTTPException(404, "Regimes not computed")

    regime_counts = df["regime"].value_counts().to_dicts()
    dominant = df["regime"].mode()[0] if len(df) > 0 else 0

    return {
        "timestamp": str(latest_ts),
        "dominant_regime": int(dominant),
        "dominant_regime_name": REGIME_NAMES.get(int(dominant), "Unknown"),
        "regime_counts": regime_counts,
        "regime_names": REGIME_NAMES,
    }


@router.get("/transitions")
async def regime_transitions(node_id: str = None):
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data")

    if node_id:
        df = df.filter(pl.col("node_id") == node_id)

    if "regime" not in df.columns:
        raise HTTPException(404, "Regimes not computed")

    regimes = df.sort("timestamp_utc")["regime"].to_numpy().astype(int)
    n_regimes = 7
    transition_matrix = np.zeros((n_regimes, n_regimes), dtype=float)

    for i in range(len(regimes) - 1):
        r_from = regimes[i]
        r_to = regimes[i + 1]
        if 0 <= r_from < n_regimes and 0 <= r_to < n_regimes:
            transition_matrix[r_from, r_to] += 1

    row_sums = transition_matrix.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    transition_matrix = transition_matrix / row_sums

    return {
        "transition_matrix": transition_matrix.tolist(),
        "regime_names": REGIME_NAMES,
    }
