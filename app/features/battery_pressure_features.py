"""
Battery synchronization pressure.

When net_battery_mw is available in the fuel mix, charge and discharge intensity are measured
directly. Otherwise, proxy signals (RT LMP, solar, renewable share, curtailment) stand in.
The proxy formulation is the weakest part of this pipeline.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.math import rolling_zscore_np, sigmoid
from app.utils.time import freq_periods


def compute(df: pl.DataFrame, freq_min: int) -> pl.DataFrame:
    p = freq_periods(freq_min)
    w24h = p["24h"]

    has_direct_battery = "net_battery_mw" in df.columns and df["net_battery_mw"].drop_nulls().len() > 0

    if has_direct_battery:
        net_bat = df["net_battery_mw"].fill_null(0.0).to_numpy().astype(float)
        charge_intensity = np.maximum(-net_bat, 0)
        discharge_intensity = np.maximum(net_bat, 0)
        battery_charge_z = rolling_zscore_np(charge_intensity, w24h)
        battery_discharge_z = rolling_zscore_np(discharge_intensity, w24h)

        df = df.with_columns([
            pl.Series("battery_charge_intensity", charge_intensity),
            pl.Series("battery_discharge_intensity", discharge_intensity),
            pl.Series("battery_charge_z", battery_charge_z),
            pl.Series("battery_discharge_z", battery_discharge_z),
        ])

        battery_charge_pressure = _sigmoid_normalize(battery_charge_z)
        battery_discharge_pressure = _sigmoid_normalize(battery_discharge_z)
    else:
        battery_charge_pressure = _compute_charge_pressure_proxy(df, w24h)
        battery_discharge_pressure = _compute_discharge_pressure_proxy(df, w24h)

    battery_synchronization_pressure = battery_charge_pressure + battery_discharge_pressure

    df = df.with_columns([
        pl.Series("battery_charge_pressure", battery_charge_pressure),
        pl.Series("battery_discharge_pressure", battery_discharge_pressure),
        pl.Series("battery_synchronization_pressure", battery_synchronization_pressure),
    ])

    return df


def _sigmoid_normalize(x: np.ndarray) -> np.ndarray:
    return sigmoid(x)


def _compute_charge_pressure_proxy(df: pl.DataFrame, w24h: int) -> np.ndarray:
    """
    battery_charge_pressure = sigmoid(
        -1.2*z(rt_lmp) + 1.0*negative_price + 0.8*z(solar_mw)
        + 0.7*z(renewable_share_of_load) - 0.5*z(congestion_component)
        + 0.5*z(curtailment)
    )
    """
    n = len(df)
    rt = df["rt_lmp"].to_numpy().astype(float) if "rt_lmp" in df.columns else np.zeros(n)
    neg = df["negative_price"].to_numpy().astype(float) if "negative_price" in df.columns else np.zeros(n)
    solar = df["solar_mw"].to_numpy().astype(float) if "solar_mw" in df.columns else np.zeros(n)
    ren_share = df["renewable_share_of_load"].to_numpy().astype(float) if "renewable_share_of_load" in df.columns else np.zeros(n)
    cong = df["congestion_component"].to_numpy().astype(float) if "congestion_component" in df.columns else np.zeros(n)

    z_rt = rolling_zscore_np(rt, w24h)
    z_solar = rolling_zscore_np(solar, w24h)
    z_ren = rolling_zscore_np(ren_share, w24h)
    z_cong = rolling_zscore_np(cong, w24h)

    linear = (
        -1.2 * z_rt
        + 1.0 * neg
        + 0.8 * z_solar
        + 0.7 * z_ren
        - 0.5 * z_cong
    )

    if "total_curtailment_mw" in df.columns:
        curt = df["total_curtailment_mw"].fill_null(0.0).to_numpy().astype(float)
        z_curt = rolling_zscore_np(curt, w24h)
        linear += 0.5 * z_curt

    return sigmoid(np.nan_to_num(linear, nan=0.0))


def _compute_discharge_pressure_proxy(df: pl.DataFrame, w24h: int) -> np.ndarray:
    """
    battery_discharge_pressure = sigmoid(
        1.2*z(rt_lmp) + 1.0*z(congestion) + 0.9*z(net_load_ramp_1h)
        + 0.8*z(spike_frequency_7d) + 0.7*z(max(da_rt_spread, 0))
    )
    """
    n = len(df)
    rt = df["rt_lmp"].to_numpy().astype(float) if "rt_lmp" in df.columns else np.zeros(n)
    cong = df["congestion_component"].to_numpy().astype(float) if "congestion_component" in df.columns else np.zeros(n)
    ramp = df["net_load_ramp_1h"].to_numpy().astype(float) if "net_load_ramp_1h" in df.columns else np.zeros(n)
    spike_freq = df["spike_frequency_7d"].to_numpy().astype(float) if "spike_frequency_7d" in df.columns else np.zeros(n)
    spread = df["da_rt_spread"].to_numpy().astype(float) if "da_rt_spread" in df.columns else np.zeros(n)
    pos_spread = np.maximum(spread, 0)

    z_rt = rolling_zscore_np(rt, w24h)
    z_cong = rolling_zscore_np(cong, w24h)
    z_ramp = rolling_zscore_np(ramp, w24h)
    z_spike = rolling_zscore_np(spike_freq, w24h)
    z_spread = rolling_zscore_np(pos_spread, w24h)

    linear = (
        1.2 * z_rt
        + 1.0 * z_cong
        + 0.9 * z_ramp
        + 0.8 * z_spike
        + 0.7 * z_spread
    )

    return sigmoid(np.nan_to_num(linear, nan=0.0))
