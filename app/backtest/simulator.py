"""
Full backtest simulator. Runs all strategies on node feature data
and produces a comprehensive results DataFrame.
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Optional

import numpy as np
import polars as pl

from app.backtest.battery import BatteryParams, BatterySimulator
from app.backtest.strategies import STRATEGIES
from app.backtest.metrics import compute_metrics
from app.utils.config import settings
from app.utils.logging import logger


def run_backtest(
    df: pl.DataFrame,
    strategies: Optional[List[str]] = None,
    params: Optional[BatteryParams] = None,
    node_id: Optional[str] = None,
) -> Dict[str, pl.DataFrame]:
    strategies = strategies or list(STRATEGIES.keys())
    params = params or BatteryParams()
    results = {}

    for strat_name in strategies:
        if strat_name not in STRATEGIES:
            logger.warning("Unknown strategy", strategy=strat_name)
            continue

        strategy_fn = STRATEGIES[strat_name]
        sim = BatterySimulator(params)
        sim.reset()

        logger.info("Running backtest strategy", strategy=strat_name, node=node_id, rows=len(df))

        rows = df.to_dicts()
        for i, row in enumerate(rows):
            rt_lmp = row.get("rt_lmp") or 0.0
            regime = int(row.get("regime") or 0)
            day_of_year = _day_of_year(row.get("timestamp_utc"))

            decision = strategy_fn(row)

            if decision.action == "charge":
                sim.charge(
                    idx=i,
                    rt_lmp=rt_lmp,
                    day_of_year=day_of_year,
                    regime=regime,
                    size_fraction=decision.size_fraction,
                    reason=decision.reason,
                )
            elif decision.action == "discharge":
                sim.discharge(
                    idx=i,
                    rt_lmp=rt_lmp,
                    day_of_year=day_of_year,
                    regime=regime,
                    size_fraction=decision.size_fraction,
                    reason=decision.reason,
                )
            else:
                sim._idle(i, rt_lmp, regime, decision.reason)

        sim_df = sim.results_to_df()
        if not sim_df.is_empty():
            # Attach timestamps and feature context
            ts_col = df.select("timestamp_utc").to_series().to_list()
            sim_df = sim_df.with_columns(
                pl.Series("timestamp_utc", ts_col[: len(sim_df)])
            )
            sim_df = sim_df.with_columns([
                pl.lit(strat_name).alias("strategy"),
                pl.lit(node_id or "unknown").alias("node_id"),
            ])
        results[strat_name] = sim_df

    return results


def _day_of_year(ts) -> int:
    if ts is None:
        return 0
    try:
        import pandas as pd
        return pd.Timestamp(ts).day_of_year
    except Exception:
        return 0


def run_all_nodes(strategies: Optional[List[str]] = None) -> Dict[str, Dict[str, pl.DataFrame]]:
    features_path = settings.parquet_dir / "node_features" / "latest.parquet"
    if not features_path.exists():
        logger.error("No node features found")
        return {}

    df = pl.read_parquet(features_path)
    all_results = {}

    for node_id in df["node_id"].unique().to_list():
        node_df = df.filter(pl.col("node_id") == node_id).sort("timestamp_utc")
        all_results[node_id] = run_backtest(node_df, strategies, node_id=node_id)

    _save_backtest_results(all_results)
    return all_results


def _save_backtest_results(all_results: Dict[str, Dict[str, pl.DataFrame]]) -> None:
    out_dir = settings.parquet_dir / "backtest"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    for node_id, strat_results in all_results.items():
        for strat_name, df in strat_results.items():
            if not df.is_empty():
                metrics = compute_metrics(df)
                _save_metrics_db(node_id, strat_name, metrics)
                all_dfs.append(df)

    if all_dfs:
        # Normalise timestamp dtype before concat to avoid schema mismatches
        normalised = []
        for d in all_dfs:
            if "timestamp_utc" in d.columns:
                d = d.with_columns(pl.col("timestamp_utc").cast(pl.Datetime("us", "UTC")))
            normalised.append(d)
        combined = pl.concat(normalised, how="diagonal")
        combined.write_parquet(out_dir / "latest.parquet")
        logger.info("Saved backtest results", rows=len(combined))


def _save_metrics_db(node_id: str, strategy: str, metrics: dict) -> None:
    try:
        from app.database.db import get_session
        from sqlalchemy import text

        with get_session() as session:
            session.execute(
                text(
                    """
                    INSERT INTO backtest_results
                        (node_id, strategy, total_revenue, net_revenue, revenue_per_mwh,
                         revenue_volatility, max_drawdown, hit_rate, avg_capture_ratio,
                         false_positive_rate, reversal_loss, avoided_loss_exhaustion, metadata)
                    VALUES
                        (:node, :strat, :total_rev, :net_rev, :rev_mwh, :vol,
                         :drawdown, :hit_rate, :capture, :fp_rate, :rev_loss, :avoided, :meta)
                    """
                ),
                {
                    "node": node_id,
                    "strat": strategy,
                    "total_rev": metrics.get("total_revenue"),
                    "net_rev": metrics.get("net_revenue"),
                    "rev_mwh": metrics.get("revenue_per_mwh"),
                    "vol": metrics.get("revenue_volatility"),
                    "drawdown": metrics.get("max_drawdown"),
                    "hit_rate": metrics.get("hit_rate"),
                    "capture": metrics.get("avg_capture_ratio"),
                    "fp_rate": metrics.get("false_positive_rate"),
                    "rev_loss": metrics.get("reversal_loss"),
                    "avoided": metrics.get("avoided_loss_exhaustion"),
                    "meta": str(metrics),
                },
            )
    except Exception as e:
        logger.warning("DB backtest save failed", error=str(e))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+", default=None)
    args = parser.parse_args()
    run_all_nodes(args.strategies)
