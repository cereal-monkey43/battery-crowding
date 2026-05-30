"""
Generates findings from statistical tests and backtest results.

Each finding is a plain sentence with exact numbers. The goal is to state what was
measured, what came out, and at what significance level -- not to interpret causality.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import polars as pl

from app.research.statistical_tests import run_all_tests
from app.backtest.metrics import compare_strategies
from app.utils.config import settings
from app.utils.logging import logger


def generate_findings(
    features_df: Optional[pl.DataFrame] = None,
    backtest_results: Optional[Dict[str, pl.DataFrame]] = None,
) -> List[Dict[str, Any]]:
    findings = []

    if features_df is None:
        p = settings.parquet_dir / "node_features" / "latest.parquet"
        if p.exists():
            features_df = pl.read_parquet(p)

    if backtest_results is None:
        p = settings.parquet_dir / "backtest" / "latest.parquet"
        if p.exists():
            bt_df = pl.read_parquet(p)
            backtest_results = {
                strat: bt_df.filter(pl.col("strategy") == strat)
                for strat in bt_df["strategy"].unique().to_list()
                if "strategy" in bt_df.columns
            }

    # Statistical test findings
    if features_df is not None and not features_df.is_empty():
        tests = run_all_tests(features_df)
        findings.extend(_findings_from_tests(tests))

    # Backtest findings
    if backtest_results:
        findings.extend(_findings_from_backtest(backtest_results))

    # Regime prevalence findings
    if features_df is not None and "regime" in features_df.columns:
        findings.extend(_findings_from_regimes(features_df))

    # Save findings
    _save_findings(findings)
    return findings


def _findings_from_tests(tests: Dict[str, Any]) -> List[Dict[str, Any]]:
    findings = []

    t1 = tests.get("test1", {})
    if "coef_exhaustion" in t1 and "pvalue_exhaustion" in t1:
        coef = t1["coef_exhaustion"]
        pval = t1["pvalue_exhaustion"]
        sig_str = "p < 0.05" if pval < 0.05 else "p >= 0.05"
        r2 = t1.get("r_squared", 0)
        findings.append({
            "category": "flexibility_exhaustion",
            "finding": (
                f"OLS regression on 1-hour spread decay: exhaustion score coefficient {coef:+.3f} "
                f"({sig_str}, p={pval:.4f}). R2={r2:.3f}. "
                f"Note: score and outcome share the same price data, so mechanical correlation is present."
            ),
            "metric": coef,
            "p_value": pval,
        })

    t2 = tests.get("test2", {})
    if "coef_sync" in t2 and "pvalue_sync" in t2:
        coef = t2["coef_sync"]
        pval = t2["pvalue_sync"]
        or_val = t2.get("odds_ratio_sync", 1.0)
        sig_str = "p < 0.05" if pval < 0.05 else "p >= 0.05"
        findings.append({
            "category": "synchronization",
            "finding": (
                f"Logit regression on 1-hour spread reversal: synchronization pressure odds ratio {or_val:.2f} "
                f"(coef={coef:+.3f}, {sig_str}, p={pval:.4f}). "
                f"Sync pressure is a market-condition proxy, not a direct observation."
            ),
            "metric": or_val,
            "p_value": pval,
        })

    t4 = tests.get("test4", {})
    pairwise = t4.get("pairwise", {})
    for metric, result in pairwise.items():
        if "pct_higher_in_exhaustion" in result:
            pct = result["pct_higher_in_exhaustion"]
            ks_p = result.get("ks_pvalue", 1.0)
            sig_str = "KS significant" if ks_p < 0.05 else "KS not significant"
            findings.append({
                "category": "regime_comparison",
                "finding": (
                    f"KS test on {metric}: Flexibility Exhaustion intervals show {pct:+.1f}% "
                    f"difference vs Opportunity Emerging intervals ({sig_str}, p={ks_p:.4f}). "
                    f"Regime frequency is low, so this comparison covers a small number of events."
                ),
                "metric": pct,
                "p_value": ks_p,
            })

    return findings


def _findings_from_backtest(backtest_results: Dict[str, pl.DataFrame]) -> List[Dict[str, Any]]:
    from app.backtest.metrics import compute_metrics

    findings = []
    strategy_metrics = {strat: compute_metrics(df) for strat, df in backtest_results.items()}

    if "C" in strategy_metrics and "B" in strategy_metrics:
        c = strategy_metrics["C"]
        b = strategy_metrics["B"]
        net_c = c.get("net_revenue", 0)
        net_b = b.get("net_revenue", 0)
        improvement = (net_c - net_b) / (abs(net_b) + 1e-9) * 100
        fp_c = c.get("false_positive_rate", 0)
        fp_b = b.get("false_positive_rate", 0)
        fp_reduction = (fp_b - fp_c) / (fp_b + 1e-9) * 100

        findings.append({
            "category": "strategy_comparison",
            "finding": (
                f"Strategy C (exhaustion-filtered) vs Strategy B (opportunity-only): "
                f"net revenue {improvement:+.1f}%, false-positive rate reduced by {fp_reduction:+.1f}%. "
                f"C=${net_c:,.0f}, B=${net_b:,.0f}. Simulated on real DA/RT prices, simplified model."
            ),
            "metric": improvement,
            "p_value": None,
        })

    if "D" in strategy_metrics and "A" in strategy_metrics:
        d = strategy_metrics["D"]
        a = strategy_metrics["A"]
        avoided = d.get("avoided_loss_exhaustion", 0)
        findings.append({
            "category": "avoided_loss",
            "finding": (
                f"Strategy D (exhaustion-avoidance) avoided approximately ${avoided:,.0f} "
                f"in losses vs naive arbitrage (Strategy A) during Flexibility Exhaustion intervals. "
                f"Magnitude depends on regime frequency in the sample -- Exhaustion is rare."
            ),
            "metric": avoided,
            "p_value": None,
        })

    for strat_name, m in strategy_metrics.items():
        capture = m.get("avg_capture_ratio", 0)
        findings.append({
            "category": "capture_ratio",
            "finding": (
                f"Strategy {strat_name}: {capture:.1%} average spread capture ratio, "
                f"{m.get('hit_rate', 0):.1%} hit rate, {m.get('total_dispatches', 0)} dispatches. "
                f"Simulated on real prices, simplified model."
            ),
            "metric": capture,
            "p_value": None,
        })

    return findings


def _findings_from_regimes(df: pl.DataFrame) -> List[Dict[str, Any]]:
    from app.features.regime_features import REGIME_NAMES

    findings = []
    regimes = df["regime"].to_numpy().astype(int)
    total = len(regimes)

    for regime_id, regime_name in REGIME_NAMES.items():
        count = int((regimes == regime_id).sum())
        pct = count / total * 100
        findings.append({
            "category": "regime_prevalence",
            "finding": (
                f"Regime {regime_id} ({regime_name}): {pct:.2f}% of intervals "
                f"({count:,} of {total:,}). Rule-based classifier, thresholds set at z-score 1.5/2.0."
            ),
            "metric": pct,
            "p_value": None,
        })

    return findings


def _save_findings(findings: List[Dict[str, Any]]) -> None:
    out_dir = settings.parquet_dir / "findings"
    out_dir.mkdir(parents=True, exist_ok=True)

    pl.DataFrame(findings).write_parquet(out_dir / "latest.parquet")

    with open(out_dir / "latest.json", "w") as f:
        json.dump({"generated_at": str(datetime.utcnow()), "findings": findings}, f, indent=2)

    logger.info("Findings saved", count=len(findings))

    try:
        from app.database.db import get_session
        from sqlalchemy import text

        with get_session() as session:
            for f in findings:
                session.execute(
                    text(
                        """
                        INSERT INTO research_findings (category, finding, metric, p_value)
                        VALUES (:cat, :find, :metric, :pval)
                        """
                    ),
                    {
                        "cat": f.get("category"),
                        "find": f.get("finding"),
                        "metric": f.get("metric"),
                        "pval": f.get("p_value"),
                    },
                )
    except Exception as e:
        logger.warning("DB findings save failed", error=str(e))


if __name__ == "__main__":
    findings = generate_findings()
    for f in findings:
        print(f["finding"])
        print()
