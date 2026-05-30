"""
Recharge scarcity, executable flexibility, and flexibility exhaustion.

All three scores are constructed from market-condition proxies, not direct battery observations.
The exhaustion score is the primary output: high values predict spread decay and reversal.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_zscore_np, sigmoid
from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w24h = p["24h"]
    w3h = p["3h"]
    w7d = p["7d"]

    n = len(df)

    rt = df["rt_lmp"].to_numpy().astype(float) if "rt_lmp" in df.columns else np.zeros(n)
    hour = df["hour_of_day"].to_numpy().astype(float) if "hour_of_day" in df.columns else np.zeros(n)
    cong_persist = df["congestion_persistence_24h"].to_numpy().astype(float) if "congestion_persistence_24h" in df.columns else np.zeros(n)
    sync_pressure = df["battery_synchronization_pressure"].to_numpy().astype(float) if "battery_synchronization_pressure" in df.columns else np.zeros(n)
    discharge_pressure = df["battery_discharge_pressure"].to_numpy().astype(float) if "battery_discharge_pressure" in df.columns else np.zeros(n)
    ramp = df["net_load_ramp_1h"].to_numpy().astype(float) if "net_load_ramp_1h" in df.columns else np.zeros(n)
    spread_vis = df["spread_visibility"].to_numpy().astype(float) if "spread_visibility" in df.columns else np.zeros(n)

    # Recharge scarcity
    rt_q20 = df["rt_lmp_q20_7d"].to_numpy().astype(float) if "rt_lmp_q20_7d" in df.columns else np.full(n, np.nanpercentile(rt, 20))
    low_price_avail = np.convolve((rt < rt_q20).astype(float), np.ones(w24h) / w24h, mode="same")

    # Solar recharge window proxy: solar is available 6am-7pm
    solar_recharge_window = np.where((hour >= 6) & (hour <= 19), 1.0, 0.0)
    if "solar_mw" in df.columns:
        solar = df["solar_mw"].to_numpy().astype(float)
        solar_recharge_window = solar_recharge_window * np.clip(solar / (np.nanmax(solar) + 1e-6), 0, 1)

    # Expected future charge price (rolling min over next 3-12h, estimated from backward look)
    future_min_price = np.full(n, np.nan)
    w_future = p["3h"]
    for i in range(n - w_future):
        future_min_price[i] = np.nanmin(rt[i : i + w_future])
    future_min_price = np.nan_to_num(future_min_price, nan=np.nanmean(rt))

    z_future_price = rolling_zscore_np(future_min_price, w24h)
    z_low_avail = rolling_zscore_np(low_price_avail, w24h)
    z_solar_window = rolling_zscore_np(solar_recharge_window, w24h)

    recharge_scarcity_score = (
        z_future_price
        - z_low_avail
        - z_solar_window
    )

    # Available battery proxy
    if "battery_discharge_intensity" in df.columns:
        discharge_intensity = df["battery_discharge_intensity"].to_numpy().astype(float)
        max_di = np.nanmax(discharge_intensity) + 1e-6
        available_battery_proxy = 1.0 - discharge_intensity / max_di
    else:
        discharge_pressure_3h_avg = np.convolve(
            discharge_pressure, np.ones(w3h) / w3h, mode="same"
        )
        available_battery_proxy = 1.0 - sigmoid(discharge_pressure_3h_avg)

    z_low_avail_flex = rolling_zscore_np(low_price_avail, w24h)
    z_solar_flex = rolling_zscore_np(solar_recharge_window, w24h)
    z_battery_proxy = rolling_zscore_np(available_battery_proxy, w24h)
    z_cong_persist = rolling_zscore_np(cong_persist, w24h)
    z_sync = rolling_zscore_np(sync_pressure, w24h)

    executable_flexibility_score = (
        0.30 * np.nan_to_num(z_low_avail_flex)
        + 0.25 * np.nan_to_num(z_solar_flex)
        + 0.20 * np.nan_to_num(z_battery_proxy)
        - 0.15 * np.nan_to_num(z_cong_persist)
        - 0.10 * np.nan_to_num(z_sync)
    )

    # Flexibility exhaustion score (high = bad, flexibility is collapsing)
    z_sync_exhaust = rolling_zscore_np(sync_pressure, w24h)
    z_ramp = rolling_zscore_np(ramp, w24h)
    z_recharge_scar = rolling_zscore_np(recharge_scarcity_score, w24h)
    z_spread_vis = rolling_zscore_np(spread_vis, w24h)
    z_exec_flex = rolling_zscore_np(executable_flexibility_score, w24h)

    flexibility_exhaustion_score = (
        0.30 * np.nan_to_num(z_sync_exhaust)
        + 0.25 * np.nan_to_num(z_cong_persist)
        + 0.20 * np.nan_to_num(z_ramp)
        + 0.15 * np.nan_to_num(z_recharge_scar)
        + 0.10 * np.nan_to_num(z_spread_vis)
        - 0.20 * np.nan_to_num(z_exec_flex)
    )

    df = df.with_columns([
        pl.Series("recharge_scarcity_score", recharge_scarcity_score),
        pl.Series("low_price_availability", low_price_avail),
        pl.Series("solar_recharge_window", solar_recharge_window),
        pl.Series("available_battery_proxy", available_battery_proxy),
        pl.Series("executable_flexibility_score", executable_flexibility_score),
        pl.Series("flexibility_exhaustion_score", flexibility_exhaustion_score),
    ])

    return df
