"""
Rule-based regime classification (0-6), evaluated in priority order.

Thresholds are approximate z-score cutoffs. They are not cross-validated.
An HMM is trained separately as a cross-check; its latent states do not map cleanly to these labels.
"""
from __future__ import annotations

import numpy as np
import polars as pl

REGIME_NAMES = {
    0: "Normal",
    1: "Opportunity Emerging",
    2: "Synchronized Charging",
    3: "Synchronized Discharge",
    4: "Flexibility Exhaustion",
    5: "Decayed Arbitrage",
    6: "Convex Congestion",
}


def classify(df: pl.DataFrame) -> pl.DataFrame:
    n = len(df)

    def _get(col: str, default: float = 0.0) -> np.ndarray:
        if col in df.columns:
            return np.nan_to_num(df[col].to_numpy().astype(float), nan=default)
        return np.full(n, default)

    opp = _get("opportunity_score")
    flex_exhaust = _get("flexibility_exhaustion_score")
    charge_pressure = _get("battery_charge_pressure")
    discharge_pressure = _get("battery_discharge_pressure")
    ren_over = _get("renewable_oversupply_score")
    ramp = _get("net_load_ramp_1h")
    exec_flex = _get("executable_flexibility_score")
    executability = _get("executability_score")
    convexity = _get("convexity_score")
    cong_z = _get("congestion_z_24h")

    # Normalize ramp for threshold comparison
    ramp_norm = np.zeros(n)
    ramp_std = np.nanstd(ramp)
    if ramp_std > 1e-6:
        ramp_norm = (ramp - np.nanmean(ramp)) / ramp_std

    regime = np.zeros(n, dtype=int)

    for i in range(n):
        if flex_exhaust[i] >= 2 and exec_flex[i] <= 0:
            regime[i] = 4  # Flexibility Exhaustion
        elif convexity[i] >= 2.5 and cong_z[i] >= 2:
            regime[i] = 6  # Convex Congestion
        elif opp[i] >= 1.5 and executability[i] <= 0:
            regime[i] = 5  # Decayed Arbitrage
        elif discharge_pressure[i] >= 1.5 and ramp_norm[i] >= 1.5:
            regime[i] = 3  # Synchronized Discharge
        elif charge_pressure[i] >= 1.5 and ren_over[i] >= 1.5:
            regime[i] = 2  # Synchronized Charging
        elif opp[i] >= 1.5 and flex_exhaust[i] < 1:
            regime[i] = 1  # Opportunity Emerging
        else:
            regime[i] = 0  # Normal

    df = df.with_columns(pl.Series("regime", regime))
    return df
