"""CAISO battery storage charge/discharge.
Derived from the fuel mix 'batteries' signal (GridStatus caiso_fuel_mix).
Positive batteries MW = discharge (supplying grid).
Negative batteries MW = charging (absorbing from grid).
CAISO does not publish individual battery SOC or private SCADA data.
"""
from __future__ import annotations

import pandas as pd
import polars as pl

from app.utils.config import settings
from app.utils.logging import logger


def fetch_battery_data(start: str, end: str) -> pl.DataFrame:
    """
    Extract battery charge/discharge from the fuel mix dataset.
    Returns empty DataFrame if battery column not present.
    """
    try:
        return _fetch_battery_gridstatus(start, end)
    except Exception as e:
        logger.warning("Battery data unavailable from GridStatus", error=str(e))
        return pl.DataFrame()


def _fetch_battery_gridstatus(start: str, end: str) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching battery proxy from GridStatus fuel mix", start=start, end=end)
    df = client.get_dataset(dataset="caiso_fuel_mix", start=start, end=end)
    return _extract_battery_signals(df)


def _extract_battery_signals(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    col_map = {
        "interval_start_utc": "timestamp_utc",
        "interval_start":     "timestamp_utc",
        "time":               "timestamp_utc",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    battery_col = next(
        (c for c in df.columns if c.lower() in ("batteries", "battery", "storage")), None
    )
    if battery_col is None:
        logger.warning("No battery column found in fuel mix data")
        return pl.DataFrame()

    df["net_battery_mw"]       = df[battery_col].fillna(0.0)
    df["battery_discharge_mw"] = df["net_battery_mw"].clip(lower=0)
    df["battery_charge_mw"]    = (-df["net_battery_mw"]).clip(lower=0)

    keep = ["timestamp_utc", "net_battery_mw", "battery_charge_mw", "battery_discharge_mw"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def save_battery_data(df: pl.DataFrame) -> None:
    if df.is_empty():
        logger.info("No battery data to save")
        return
    out_dir = settings.parquet_dir / "batteries"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    df.write_parquet(out_dir / f"{ts_min}_{ts_max}.parquet")
    logger.info("Saved battery parquet", rows=len(df))
