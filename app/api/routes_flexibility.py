from __future__ import annotations

import polars as pl
from fastapi import APIRouter, HTTPException

from app.utils.config import settings

router = APIRouter()


def _load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    if not p.exists():
        return pl.DataFrame()
    return pl.read_parquet(p)


@router.get("/latest")
async def flexibility_latest():
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data")

    latest_ts = df["timestamp_utc"].max()
    df = df.filter(pl.col("timestamp_utc") == latest_ts)

    cols = [
        "node_id", "timestamp_utc",
        "executable_flexibility_score", "flexibility_exhaustion_score",
        "battery_synchronization_pressure", "recharge_scarcity_score",
        "opportunity_score", "regime",
    ]
    available = [c for c in cols if c in df.columns]
    return {"timestamp": str(latest_ts), "data": df.select(available).to_dicts()}


@router.get("/exhaustion-leaderboard")
async def exhaustion_leaderboard(top_n: int = 20):
    df = _load_features()
    if df.is_empty():
        raise HTTPException(404, "No feature data")

    latest_ts = df["timestamp_utc"].max()
    df = df.filter(pl.col("timestamp_utc") == latest_ts)

    if "flexibility_exhaustion_score" not in df.columns:
        raise HTTPException(404, "flexibility_exhaustion_score not computed")

    leaderboard = (
        df.sort("flexibility_exhaustion_score", descending=True)
        .head(top_n)
        .select([
            "node_id",
            "flexibility_exhaustion_score",
            "executable_flexibility_score",
            "battery_synchronization_pressure",
            "regime",
        ])
    )
    return {"leaderboard": leaderboard.to_dicts()}
