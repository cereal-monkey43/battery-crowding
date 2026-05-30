"""Walk-forward backtest validation."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import polars as pl

from app.backtest.battery import BatteryParams
from app.backtest.metrics import compute_metrics
from app.backtest.simulator import run_backtest
from app.utils.logging import logger


def walk_forward_backtest(
    df: pl.DataFrame,
    strategies: Optional[List[str]] = None,
    train_periods: int = 2016,
    test_periods: int = 672,
    step_periods: int = 672,
    params: Optional[BatteryParams] = None,
) -> pl.DataFrame:
    """
    Walk-forward backtest. Train on train_periods, test on test_periods, step forward.
    Returns per-fold metrics.
    """
    n = len(df)
    results_rows = []
    fold = 0

    for train_start in range(0, n - train_periods - test_periods, step_periods):
        train_end = train_start + train_periods
        test_end = min(train_end + test_periods, n)

        test_df = df[train_end:test_end]
        if len(test_df) < 10:
            break

        fold_results = run_backtest(test_df, strategies, params)

        for strat_name, strat_df in fold_results.items():
            m = compute_metrics(strat_df)
            m["fold"] = fold
            m["strategy"] = strat_name
            m["test_start_idx"] = train_end
            m["test_end_idx"] = test_end
            results_rows.append({
                "fold": fold,
                "strategy": strat_name,
                "net_revenue": m.get("net_revenue", 0),
                "hit_rate": m.get("hit_rate", 0),
                "avg_capture_ratio": m.get("avg_capture_ratio", 0),
                "max_drawdown": m.get("max_drawdown", 0),
                "false_positive_rate": m.get("false_positive_rate", 0),
            })

        fold += 1
        logger.info("Walk-forward fold complete", fold=fold)

    if not results_rows:
        return pl.DataFrame()

    return pl.DataFrame(results_rows)
