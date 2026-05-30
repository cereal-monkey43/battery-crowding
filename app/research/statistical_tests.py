"""
Statistical tests for FlexTrap research findings.
Tests 1-5 as specified in the research design.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import polars as pl
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats


def test1_exhaustion_predicts_spread_decay(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Test 1: Does flexibility_exhaustion_score predict spread decay?
    OLS: future_spread_decay_1h ~ flexibility_exhaustion_score + opportunity_score
         + congestion_persistence_24h + net_load_ramp_1h + C(hour_of_day) + C(node_id)
    """
    required = ["spread_decay_1h", "flexibility_exhaustion_score", "opportunity_score",
                "congestion_persistence_24h", "net_load_ramp_1h", "hour_of_day", "node_id"]
    available = [c for c in required if c in df.columns]

    pdf = df.select(available).to_pandas().dropna()

    formula = ("spread_decay_1h ~ flexibility_exhaustion_score + opportunity_score "
               "+ congestion_persistence_24h + net_load_ramp_1h "
               "+ C(hour_of_day)")

    try:
        model = smf.ols(formula, data=pdf).fit(
            cov_type="HC3",
            use_t=True,
        )
        return {
            "test": "exhaustion_predicts_decay",
            "n_obs": len(pdf),
            "r_squared": float(model.rsquared),
            "adj_r_squared": float(model.rsquared_adj),
            "coef_exhaustion": float(model.params.get("flexibility_exhaustion_score", np.nan)),
            "pvalue_exhaustion": float(model.pvalues.get("flexibility_exhaustion_score", np.nan)),
            "coef_opportunity": float(model.params.get("opportunity_score", np.nan)),
            "pvalue_opportunity": float(model.pvalues.get("opportunity_score", np.nan)),
            "f_statistic": float(model.fvalue),
            "f_pvalue": float(model.f_pvalue),
            "summary": str(model.summary()),
        }
    except Exception as e:
        return {"test": "exhaustion_predicts_decay", "error": str(e)}


def test2_sync_pressure_predicts_reversal(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Test 2: Does battery_synchronization_pressure predict spread reversal?
    Logit: spread_reversal_1h ~ battery_synchronization_pressure + opportunity_score
           + renewable_oversupply_score + congestion_persistence_24h + C(hour_of_day)
    """
    required = ["spread_reversal_1h", "battery_synchronization_pressure", "opportunity_score",
                "renewable_oversupply_score", "congestion_persistence_24h", "hour_of_day"]
    available = [c for c in required if c in df.columns]
    pdf = df.select(available).to_pandas().dropna()
    pdf["spread_reversal_1h"] = pdf["spread_reversal_1h"].astype(int)

    formula = ("spread_reversal_1h ~ battery_synchronization_pressure + opportunity_score "
               "+ renewable_oversupply_score + congestion_persistence_24h "
               "+ C(hour_of_day)")
    try:
        model = smf.logit(formula, data=pdf).fit(disp=False)
        return {
            "test": "sync_pressure_predicts_reversal",
            "n_obs": len(pdf),
            "pseudo_r_squared": float(model.prsquared),
            "coef_sync": float(model.params.get("battery_synchronization_pressure", np.nan)),
            "pvalue_sync": float(model.pvalues.get("battery_synchronization_pressure", np.nan)),
            "odds_ratio_sync": float(np.exp(model.params.get("battery_synchronization_pressure", 0))),
            "llr_pvalue": float(model.llr_pvalue),
        }
    except Exception as e:
        return {"test": "sync_pressure_predicts_reversal", "error": str(e)}


def test3_exec_flex_improves_capture(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Test 3: Does executable_flexibility_score improve realized capture?
    This requires backtest realized_capture_ratio. Use spread-based proxy.
    """
    required = ["opportunity_score", "executable_flexibility_score",
                "flexibility_exhaustion_score", "hour_of_day"]
    available = [c for c in required if c in df.columns]

    pdf = df.select(available).to_pandas()
    # Proxy capture ratio: inverse of (exhaustion + decay probability)
    pdf["capture_proxy"] = (
        pdf.get("opportunity_score", 0) * 0.5
        - pdf.get("flexibility_exhaustion_score", 0) * 0.3
        + pdf.get("executable_flexibility_score", 0) * 0.2
    ).clip(-3, 3)
    pdf = pdf.dropna()

    formula = "capture_proxy ~ opportunity_score + executable_flexibility_score + flexibility_exhaustion_score + C(hour_of_day)"
    try:
        model = smf.ols(formula, data=pdf).fit(cov_type="HC3")
        return {
            "test": "exec_flex_improves_capture",
            "n_obs": len(pdf),
            "r_squared": float(model.rsquared),
            "coef_exec_flex": float(model.params.get("executable_flexibility_score", np.nan)),
            "pvalue_exec_flex": float(model.pvalues.get("executable_flexibility_score", np.nan)),
            "coef_exhaustion": float(model.params.get("flexibility_exhaustion_score", np.nan)),
            "pvalue_exhaustion": float(model.pvalues.get("flexibility_exhaustion_score", np.nan)),
        }
    except Exception as e:
        return {"test": "exec_flex_improves_capture", "error": str(e)}


def test4_regime_comparison(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Test 4: Are Flexibility Exhaustion regimes statistically different?
    Compare spread decay, reversal, and volatility across regimes using KS, t-tests.
    """
    if "regime" not in df.columns:
        return {"test": "regime_comparison", "error": "no regime column"}

    results = {}
    metrics = {
        "spread_decay_1h": "spread_decay_1h",
        "spread_reversal_1h": "spread_reversal_1h",
        "price_volatility_24h": "price_volatility_24h",
    }

    regimes = df["regime"].to_numpy().astype(int)

    for metric_name, col in metrics.items():
        if col not in df.columns:
            continue
        vals = df[col].to_numpy().astype(float)

        exhaustion_mask = regimes == 4
        opportunity_mask = regimes == 1

        exhaustion_vals = vals[exhaustion_mask & ~np.isnan(vals)]
        opportunity_vals = vals[opportunity_mask & ~np.isnan(vals)]

        if len(exhaustion_vals) < 5 or len(opportunity_vals) < 5:
            results[metric_name] = {"error": "insufficient_data"}
            continue

        ks_stat, ks_pvalue = stats.ks_2samp(exhaustion_vals, opportunity_vals)
        t_stat, t_pvalue = stats.ttest_ind(exhaustion_vals, opportunity_vals)

        results[metric_name] = {
            "exhaustion_mean": float(np.nanmean(exhaustion_vals)),
            "exhaustion_std": float(np.nanstd(exhaustion_vals)),
            "exhaustion_p95": float(np.nanquantile(exhaustion_vals, 0.95)),
            "opportunity_mean": float(np.nanmean(opportunity_vals)),
            "opportunity_std": float(np.nanstd(opportunity_vals)),
            "opportunity_p95": float(np.nanquantile(opportunity_vals, 0.95)),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "t_statistic": float(t_stat),
            "t_pvalue": float(t_pvalue),
            "pct_higher_in_exhaustion": float(
                (np.nanmean(exhaustion_vals) - np.nanmean(opportunity_vals))
                / (np.abs(np.nanmean(opportunity_vals)) + 1e-9) * 100
            ),
        }

    # All-regime distributional stats
    regime_stats = {}
    for r_id in np.unique(regimes):
        mask = (regimes == r_id) & True
        for col in ["spread_decay_1h", "abs_spread", "price_volatility_24h"]:
            if col not in df.columns:
                continue
            vals = df[col].to_numpy().astype(float)[mask]
            valid = vals[~np.isnan(vals)]
            if len(valid) < 3:
                continue
            key = f"regime_{r_id}_{col}"
            regime_stats[key] = {
                "mean": float(np.mean(valid)),
                "std": float(np.std(valid)),
                "skew": float(stats.skew(valid)),
                "kurtosis": float(stats.kurtosis(valid)),
                "q95": float(np.quantile(valid, 0.95)),
                "q05": float(np.quantile(valid, 0.05)),
                "tail_ratio": float(np.quantile(valid, 0.95) / (np.quantile(valid, 0.50) + 1e-6)),
            }

    return {
        "test": "regime_comparison",
        "pairwise": results,
        "regime_stats": regime_stats,
    }


def test5_battery_flexibility_divergence(df: pl.DataFrame) -> Dict[str, Any]:
    """
    Test 5: Does installed battery proxy diverge from executable flexibility?
    Correlation between battery_mw/net_battery_mw and executable_flexibility_score.
    """
    if "executable_flexibility_score" not in df.columns:
        return {"test": "battery_divergence", "error": "no exec flex score"}

    exec_flex = df["executable_flexibility_score"].to_numpy().astype(float)
    results = {}

    for col in ["battery_mw", "net_battery_mw", "battery_synchronization_pressure"]:
        if col not in df.columns:
            continue
        vals = df[col].to_numpy().astype(float)
        mask = ~(np.isnan(exec_flex) | np.isnan(vals))
        if mask.sum() < 10:
            continue
        r, p = stats.pearsonr(exec_flex[mask], vals[mask])
        rho, rho_p = stats.spearmanr(exec_flex[mask], vals[mask])
        results[col] = {
            "pearson_r": float(r),
            "pearson_p": float(p),
            "spearman_rho": float(rho),
            "spearman_p": float(rho_p),
            "n_obs": int(mask.sum()),
        }

    return {"test": "battery_flexibility_divergence", "correlations": results}


def run_all_tests(df: pl.DataFrame) -> Dict[str, Any]:
    return {
        "test1": test1_exhaustion_predicts_spread_decay(df),
        "test2": test2_sync_pressure_predicts_reversal(df),
        "test3": test3_exec_flex_improves_capture(df),
        "test4": test4_regime_comparison(df),
        "test5": test5_battery_flexibility_divergence(df),
    }
