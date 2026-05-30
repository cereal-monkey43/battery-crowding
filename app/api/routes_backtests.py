from __future__ import annotations

import polars as pl
from fastapi import APIRouter, HTTPException

from app.backtest.metrics import compute_metrics, compare_strategies
from app.utils.config import settings

router = APIRouter()


@router.get("/{node_id}")
async def backtest_results(node_id: str):
    p = settings.parquet_dir / "backtest" / "latest.parquet"
    if not p.exists():
        raise HTTPException(404, "No backtest results")

    df = pl.read_parquet(p)

    if "node_id" in df.columns:
        df = df.filter(pl.col("node_id") == node_id)

    if df.is_empty():
        raise HTTPException(404, f"No backtest results for {node_id}")

    if "strategy" not in df.columns:
        raise HTTPException(500, "Missing strategy column in backtest results")

    strategy_results = {
        strat: df.filter(pl.col("strategy") == strat)
        for strat in df["strategy"].unique().to_list()
    }

    comparison = compare_strategies(strategy_results)
    return {
        "node_id": node_id,
        "strategy_comparison": comparison.to_dicts(),
        "strategies": list(strategy_results.keys()),
    }
