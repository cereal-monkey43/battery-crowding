"""Comprehensive backtest performance metrics."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import polars as pl


def compute_metrics(df: pl.DataFrame) -> Dict[str, Any]:
    if df.is_empty():
        return {}

    pnl = df["net_pnl"].to_numpy().astype(float)
    revenue = df["revenue"].to_numpy().astype(float)
    actions = df["action"].to_list()
    regimes = df["regime"].to_numpy().astype(int) if "regime" in df.columns else np.zeros(len(df))
    mwh = df["mwh"].to_numpy().astype(float)

    active_mask = np.array([a != "idle" for a in actions])
    dispatch_mask = np.array([a == "discharge" for a in actions])
    charge_mask = np.array([a == "charge" for a in actions])

    total_revenue = float(np.sum(revenue[dispatch_mask])) - float(np.abs(np.sum(revenue[charge_mask])))
    net_revenue = float(np.sum(pnl))
    total_mwh = float(np.sum(mwh[active_mask]))
    revenue_per_mwh = net_revenue / total_mwh if total_mwh > 0 else 0.0

    cumulative_pnl = np.cumsum(pnl)
    running_max = np.maximum.accumulate(cumulative_pnl)
    drawdown = running_max - cumulative_pnl
    max_drawdown = float(np.max(drawdown))

    revenue_volatility = float(np.std(pnl[active_mask])) if active_mask.sum() > 1 else 0.0
    hit_rate = float((pnl[active_mask] > 0).mean()) if active_mask.sum() > 0 else 0.0

    # Spread capture ratio approximation
    rt_lmp = df["rt_lmp"].to_numpy().astype(float)
    avg_rt_lmp = float(np.mean(np.abs(rt_lmp[dispatch_mask]))) if dispatch_mask.sum() > 0 else 1.0
    avg_capture_ratio = min(revenue_per_mwh / avg_rt_lmp, 1.0) if avg_rt_lmp > 0 else 0.0

    # False positive rate: dispatched but got <= 0 PnL
    dispatched = active_mask.sum()
    false_positives = int((pnl[active_mask] <= 0).sum())
    false_positive_rate = false_positives / dispatched if dispatched > 0 else 0.0

    reversal_loss = float(np.sum(pnl[(pnl < 0) & active_mask]))

    # Avoided loss: intervals in exhaustion regime where strategy idled
    exhaustion_idle = (~active_mask) & (regimes == 4)
    # Counterfactual: assume naive would have lost ~5% of avg LMP * power
    params_power = 10.0
    hypothetical_naive_loss = -float(np.sum(np.abs(rt_lmp[exhaustion_idle]))) * params_power * 0.05
    avoided_loss_exhaustion = -hypothetical_naive_loss

    # Performance by regime
    by_regime = {}
    for regime_id in np.unique(regimes):
        mask = (regimes == regime_id) & active_mask
        if mask.sum() > 0:
            by_regime[int(regime_id)] = {
                "net_pnl": float(np.sum(pnl[mask])),
                "hit_rate": float((pnl[mask] > 0).mean()),
                "count": int(mask.sum()),
            }

    # Performance by hour
    by_hour: Dict[int, dict] = {}
    if "timestamp_utc" in df.columns:
        try:
            hours = pl.Series(
                "h",
                [_extract_hour(ts) for ts in df["timestamp_utc"].to_list()]
            ).to_numpy().astype(int)
            for h in range(24):
                mask = (hours == h) & active_mask
                if mask.sum() > 0:
                    by_hour[h] = {
                        "net_pnl": float(np.sum(pnl[mask])),
                        "hit_rate": float((pnl[mask] > 0).mean()),
                        "count": int(mask.sum()),
                    }
        except Exception:
            pass

    return {
        "total_revenue": total_revenue,
        "net_revenue": net_revenue,
        "revenue_per_mwh": revenue_per_mwh,
        "revenue_volatility": revenue_volatility,
        "max_drawdown": max_drawdown,
        "hit_rate": hit_rate,
        "avg_capture_ratio": avg_capture_ratio,
        "false_positive_rate": false_positive_rate,
        "reversal_loss": reversal_loss,
        "avoided_loss_exhaustion": avoided_loss_exhaustion,
        "total_dispatches": int(active_mask.sum()),
        "total_mwh_dispatched": total_mwh,
        "by_regime": by_regime,
        "by_hour": by_hour,
    }


def _extract_hour(ts) -> int:
    try:
        import pandas as pd
        return pd.Timestamp(ts).hour
    except Exception:
        return 0


def compare_strategies(results: Dict[str, pl.DataFrame]) -> pl.DataFrame:
    rows = []
    for strat_name, df in results.items():
        m = compute_metrics(df)
        rows.append({
            "strategy": strat_name,
            "net_revenue": m.get("net_revenue", 0),
            "revenue_per_mwh": m.get("revenue_per_mwh", 0),
            "max_drawdown": m.get("max_drawdown", 0),
            "hit_rate": m.get("hit_rate", 0),
            "avg_capture_ratio": m.get("avg_capture_ratio", 0),
            "false_positive_rate": m.get("false_positive_rate", 0),
            "reversal_loss": m.get("reversal_loss", 0),
            "avoided_loss": m.get("avoided_loss_exhaustion", 0),
            "total_dispatches": m.get("total_dispatches", 0),
        })
    return pl.DataFrame(rows)
