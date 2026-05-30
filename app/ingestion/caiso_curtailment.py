"""CAISO renewable curtailment ingestion.
GridStatus dataset: caiso_curtailment
Confirmed columns: interval_start_utc, curtailment_type, curtailment_reason,
                   fuel_type, curtailment_mwh, curtailment_mw
"""
from __future__ import annotations

import pandas as pd
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from app.utils.config import settings
from app.utils.logging import logger


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def fetch_curtailment(start: str, end: str) -> pl.DataFrame:
    try:
        return _fetch_curtailment_gridstatus(start, end)
    except Exception as e:
        logger.warning("Curtailment fetch failed, returning empty", error=str(e))
        return pl.DataFrame()


def _fetch_curtailment_gridstatus(start: str, end: str) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching curtailment from GridStatus", start=start, end=end)
    df = client.get_dataset(dataset="caiso_curtailment", start=start, end=end)
    return _normalize_curtailment(df)


def _normalize_curtailment(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    col_map = {
        "interval_start_utc": "timestamp_utc",
        "interval_start":     "timestamp_utc",
        "time":               "timestamp_utc",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    # Pivot by fuel_type to get solar vs wind curtailment columns
    if "fuel_type" in df.columns and "curtailment_mw" in df.columns:
        solar_mask = df["fuel_type"].str.lower().str.contains("solar", na=False)
        wind_mask  = df["fuel_type"].str.lower().str.contains("wind", na=False)

        solar_df = (
            df[solar_mask].groupby("timestamp_utc")["curtailment_mw"]
            .sum().reset_index().rename(columns={"curtailment_mw": "solar_curtailment_mw"})
        )
        wind_df = (
            df[wind_mask].groupby("timestamp_utc")["curtailment_mw"]
            .sum().reset_index().rename(columns={"curtailment_mw": "wind_curtailment_mw"})
        )
        ts_df = df[["timestamp_utc"]].drop_duplicates()
        merged = ts_df.merge(solar_df, on="timestamp_utc", how="left")
        merged = merged.merge(wind_df,  on="timestamp_utc", how="left")
        merged["solar_curtailment_mw"] = merged.get("solar_curtailment_mw", 0).fillna(0.0)
        merged["wind_curtailment_mw"]  = merged.get("wind_curtailment_mw", 0).fillna(0.0)
        df = merged
    else:
        # Fallback: use curtailment_mw as solar proxy
        col_map2 = {"curtailment_mw": "solar_curtailment_mw"}
        df = df.rename(columns={k: v for k, v in col_map2.items() if k in df.columns})
        df["solar_curtailment_mw"] = df.get("solar_curtailment_mw", pd.Series(dtype=float)).fillna(0.0)
        df["wind_curtailment_mw"]  = 0.0

    df["total_curtailment_mw"] = (
        df["solar_curtailment_mw"].fillna(0) + df["wind_curtailment_mw"].fillna(0)
    )
    df["data_source"] = "gridstatus"

    keep = ["timestamp_utc", "solar_curtailment_mw", "wind_curtailment_mw",
            "total_curtailment_mw", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def save_curtailment(df: pl.DataFrame) -> None:
    if df.is_empty():
        logger.info("No curtailment data to save")
        return
    out_dir = settings.parquet_dir / "curtailment"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    df.write_parquet(out_dir / f"{ts_min}_{ts_max}.parquet")
    logger.info("Saved curtailment parquet", rows=len(df))
