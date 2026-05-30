"""CAISO system load ingestion.
GridStatus dataset: caiso_load
Confirmed columns: interval_start_utc, interval_end_utc, load
"""
from __future__ import annotations

import pandas as pd
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from app.utils.config import settings
from app.utils.logging import logger


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def fetch_load(start: str, end: str) -> pl.DataFrame:
    if not settings.gridstatus_api_key:
        raise RuntimeError("GRIDSTATUS_API_KEY not set")
    try:
        return _fetch_load_gridstatus(start, end)
    except Exception as e:
        logger.warning("GridStatus load failed, trying OASIS", error=str(e))
        return _fetch_load_oasis(start, end)


def _fetch_load_gridstatus(start: str, end: str) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching system load from GridStatus", start=start, end=end)
    df = client.get_dataset(dataset="caiso_load", start=start, end=end)
    return _normalize_load_gs(df)


def _normalize_load_gs(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    col_map = {
        "interval_start_utc": "timestamp_utc",
        "interval_start":     "timestamp_utc",
        "time":               "timestamp_utc",
        "load":               "actual_load_mw",    # GridStatus: lowercase 'load'
        "Load":               "actual_load_mw",
        "Forecast Load":      "forecast_load_mw",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    if "forecast_load_mw" not in df.columns:
        df["forecast_load_mw"] = df.get("actual_load_mw")
    if "actual_load_mw" not in df.columns:
        raise ValueError(f"No load column found: {list(df.columns)}")

    df["load_error_mw"] = (
        df["actual_load_mw"].astype(float) - df["forecast_load_mw"].astype(float)
    )
    df["data_source"] = "gridstatus"

    keep = ["timestamp_utc", "actual_load_mw", "forecast_load_mw", "load_error_mw", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def _fetch_load_oasis(start: str, end: str) -> pl.DataFrame:
    import requests, zipfile, io
    start_dt = pd.Timestamp(start).strftime("%Y%m%dT00:00-0000")
    end_dt   = pd.Timestamp(end).strftime("%Y%m%dT23:59-0000")
    params = {
        "queryname": "SLD_FCST", "market_run_id": "RTM",
        "startdatetime": start_dt, "enddatetime": end_dt,
        "version": 1, "resultformat": 6,
    }
    resp = requests.get(settings.caiso_oasis_url, params=params, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)
    return _normalize_load_oasis(df)


def _normalize_load_oasis(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    if "INTERVALSTARTTIME_GMT" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["INTERVALSTARTTIME_GMT"], utc=True)
    col_map = {"MW": "actual_load_mw", "LOAD": "actual_load_mw"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if "actual_load_mw" not in df.columns:
        df["actual_load_mw"] = None
    df["forecast_load_mw"] = df["actual_load_mw"]
    df["load_error_mw"]    = 0.0
    df["data_source"]      = "caiso_oasis"
    keep = ["timestamp_utc", "actual_load_mw", "forecast_load_mw", "load_error_mw", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def save_load(df: pl.DataFrame) -> None:
    out_dir = settings.parquet_dir / "load"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    df.write_parquet(out_dir / f"{ts_min}_{ts_max}.parquet")
    logger.info("Saved load parquet", rows=len(df))
    _upsert_load_db(df)


def _upsert_load_db(df: pl.DataFrame) -> None:
    from app.database.db import get_session, health_check
    if not health_check():
        return
    from sqlalchemy import text
    pdf = df.to_pandas()
    with get_session() as session:
        for _, row in pdf.iterrows():
            session.execute(
                text("""
                    INSERT INTO system_load
                        (timestamp_utc, actual_load_mw, forecast_load_mw, load_error_mw)
                    VALUES (:ts, :actual, :forecast, :err)
                    ON CONFLICT (timestamp_utc) DO UPDATE SET
                        actual_load_mw=EXCLUDED.actual_load_mw,
                        forecast_load_mw=EXCLUDED.forecast_load_mw,
                        load_error_mw=EXCLUDED.load_error_mw
                """),
                {"ts": row.get("timestamp_utc"), "actual": row.get("actual_load_mw"),
                 "forecast": row.get("forecast_load_mw"), "err": row.get("load_error_mw")},
            )
