from __future__ import annotations

from typing import List, Optional

import polars as pl
from fastapi import APIRouter, HTTPException, Query

from app.utils.config import settings

router = APIRouter()


def _sanitize_for_json(df: pl.DataFrame) -> pl.DataFrame:
    """Convert datetime cols to ISO strings and replace NaN/Inf floats with null."""
    if "timestamp_utc" in df.columns:
        df = df.with_columns(
            pl.col("timestamp_utc").dt.to_string("%Y-%m-%dT%H:%M:%S+00:00")
        )
    float_cols = [c for c, t in zip(df.columns, df.dtypes) if t == pl.Float64]
    if float_cols:
        df = df.with_columns(
            [pl.col(c).fill_nan(None) for c in float_cols]
        )
    return df


def _load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    if not p.exists():
        return pl.DataFrame()
    return pl.read_parquet(p)


@router.get("")
async def list_nodes():
    df = _load_features()
    if df.is_empty():
        return {"nodes": settings.node_list}
    return {"nodes": df["node_id"].unique().to_list()}


@router.get("/{node_id}/features")
async def node_features(
    node_id: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    limit: int = Query(default=288, le=10000),
):
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data available")

    df = df.filter(pl.col("node_id") == node_id)
    if df.is_empty():
        raise HTTPException(404, f"Node {node_id} not found")

    if start:
        df = df.filter(pl.col("timestamp_utc") >= pl.lit(start).str.strptime(pl.Datetime))
    if end:
        df = df.filter(pl.col("timestamp_utc") <= pl.lit(end).str.strptime(pl.Datetime))

    df = df.sort("timestamp_utc").tail(limit)
    df = _sanitize_for_json(df)
    return {"node_id": node_id, "count": len(df), "data": df.to_dicts()}


@router.get("/{node_id}/signals/latest")
async def node_latest_signals(node_id: str):
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data available")

    df = df.filter(pl.col("node_id") == node_id).sort("timestamp_utc").tail(1)
    if df.is_empty():
        raise HTTPException(404, f"Node {node_id} not found")

    row = _sanitize_for_json(df).to_dicts()[0]
    preds_path = settings.parquet_dir / "predictions" / "latest.parquet"
    if preds_path.exists():
        preds = pl.read_parquet(preds_path)
        node_preds = preds.filter(pl.col("node_id") == node_id).sort("timestamp_utc").tail(1)
        if not node_preds.is_empty():
            row.update(node_preds.to_dicts()[0])

    return {"node_id": node_id, "signals": row}
