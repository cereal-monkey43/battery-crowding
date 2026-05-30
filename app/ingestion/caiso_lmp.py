"""
CAISO Day-Ahead and Real-Time LMP ingestion via GridStatus.
Falls back to CAISO OASIS direct API if GridStatus is unavailable.
Dataset names confirmed against GridStatus API v0.15:
  DA  → caiso_lmp_day_ahead_hourly
  RT  → caiso_lmp_real_time_5_min
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import List, Optional

import pandas as pd
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from app.utils.config import settings
from app.utils.logging import logger

CAISO_DA_MARKET = "DAM"
CAISO_RT_MARKET = "RTM"

HUB_NODES = [
    "TH_NP15_GEN-APND",
    "TH_SP15_GEN-APND",
    "TH_ZP26_GEN-APND",
]

DLAP_NODES = [
    "DLAP_PGAE-APND",
    "DLAP_SCE-APND",
    "DLAP_SDGE-APND",
]

DEFAULT_NODES = HUB_NODES + DLAP_NODES


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def fetch_da_lmp(
    start: str,
    end: str,
    nodes: Optional[List[str]] = None,
) -> pl.DataFrame:
    """Fetch CAISO day-ahead LMP. Tries GridStatus, falls back to OASIS."""
    nodes = nodes or DEFAULT_NODES
    if not settings.gridstatus_api_key:
        raise RuntimeError("GRIDSTATUS_API_KEY not set — cannot fetch real CAISO data")
    try:
        return _fetch_da_gridstatus(start, end, nodes)
    except Exception as e:
        logger.warning("GridStatus DA LMP failed, trying OASIS", error=str(e))
        return _fetch_da_oasis(start, end, nodes)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def fetch_rt_lmp(
    start: str,
    end: str,
    nodes: Optional[List[str]] = None,
) -> pl.DataFrame:
    """Fetch CAISO real-time 5-min LMP. Tries GridStatus, falls back to OASIS."""
    nodes = nodes or DEFAULT_NODES
    if not settings.gridstatus_api_key:
        raise RuntimeError("GRIDSTATUS_API_KEY not set — cannot fetch real CAISO data")
    try:
        return _fetch_rt_gridstatus(start, end, nodes)
    except Exception as e:
        logger.warning("GridStatus RT LMP failed, trying OASIS", error=str(e))
        return _fetch_rt_oasis(start, end, nodes)


# ── backwards compat aliases ─────────────────────────────────────────────────
fetch_da_lmp_gridstatus = fetch_da_lmp
fetch_rt_lmp_gridstatus = fetch_rt_lmp


def _fetch_da_gridstatus(start: str, end: str, nodes: List[str]) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching DA LMP from GridStatus", start=start, end=end, nodes=len(nodes))
    # Fetch each node individually — filter_value list with '=' only returns one node
    frames = []
    for node in nodes:
        df = client.get_dataset(
            dataset="caiso_lmp_day_ahead_hourly",
            start=start, end=end,
            filter_column="location", filter_value=node,
        )
        if len(df) > 0:
            frames.append(_normalize_lmp(df, market=CAISO_DA_MARKET, source="gridstatus"))
    return pl.concat(frames) if frames else pl.DataFrame()


def _fetch_rt_gridstatus(start: str, end: str, nodes: List[str]) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching RT LMP from GridStatus", start=start, end=end, nodes=len(nodes))
    frames = []
    for node in nodes:
        df = client.get_dataset(
            dataset="caiso_lmp_real_time_5_min",
            start=start, end=end,
            filter_column="location", filter_value=node,
        )
        if len(df) > 0:
            frames.append(_normalize_lmp(df, market=CAISO_RT_MARKET, source="gridstatus"))
    return pl.concat(frames) if frames else pl.DataFrame()


def _normalize_lmp(df: pd.DataFrame, market: str, source: str) -> pl.DataFrame:
    """Normalize GridStatus LMP response (confirmed column names from API)."""
    df = df.copy()
    # GridStatus uses interval_start_utc; OASIS uses INTERVALSTARTTIME_GMT
    col_map = {
        "interval_start_utc": "timestamp_utc",
        "interval_start":     "timestamp_utc",
        "time":               "timestamp_utc",
        "location":           "node_id",
        "loss":               "losses",    # GridStatus uses 'loss', not 'losses'
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if "timestamp_utc" not in df.columns:
        raise ValueError(f"No timestamp column in LMP data: {list(df.columns)}")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df["market"]      = market
    df["data_source"] = source

    for col in ["lmp", "energy", "congestion", "losses"]:
        if col not in df.columns:
            df[col] = None

    keep = ["timestamp_utc", "node_id", "market", "lmp", "energy", "congestion", "losses", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def _fetch_da_oasis(start: str, end: str, nodes: List[str]) -> pl.DataFrame:
    import requests, zipfile, io
    node_str  = ",".join(nodes)
    start_str = pd.Timestamp(start).strftime("%Y%m%dT00:00-0000")
    end_str   = pd.Timestamp(end).strftime("%Y%m%dT23:59-0000")
    params = {
        "queryname": "PRC_LMP", "market_run_id": "DAM",
        "node": node_str, "startdatetime": start_str, "enddatetime": end_str,
        "version": 1, "resultformat": 6,
    }
    logger.info("Fetching DA LMP from CAISO OASIS", start=start, end=end)
    resp = requests.get(settings.caiso_oasis_url, params=params, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)
    return _normalize_oasis_lmp(df, market=CAISO_DA_MARKET)


def _fetch_rt_oasis(start: str, end: str, nodes: List[str]) -> pl.DataFrame:
    import requests, zipfile, io
    node_str  = ",".join(nodes)
    start_str = pd.Timestamp(start).strftime("%Y%m%dT00:00-0000")
    end_str   = pd.Timestamp(end).strftime("%Y%m%dT23:59-0000")
    params = {
        "queryname": "PRC_INTVL_LMP", "market_run_id": "RTM",
        "node": node_str, "startdatetime": start_str, "enddatetime": end_str,
        "version": 1, "resultformat": 6,
    }
    logger.info("Fetching RT LMP from CAISO OASIS", start=start, end=end)
    resp = requests.get(settings.caiso_oasis_url, params=params, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)
    return _normalize_oasis_lmp(df, market=CAISO_RT_MARKET)


def _normalize_oasis_lmp(df: pd.DataFrame, market: str) -> pl.DataFrame:
    df = df.copy()
    col_map = {
        "INTERVALSTARTTIME_GMT": "timestamp_utc",
        "NODE": "node_id",
        "MW":   "lmp",
        "LMP_TYPE": "lmp_type",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    if "lmp_type" in df.columns:
        pivot = df.pivot_table(
            index=["timestamp_utc", "node_id"], columns="lmp_type",
            values="lmp", aggfunc="first",
        ).reset_index()
        pivot.columns.name = None
        pivot = pivot.rename(columns={"LMP": "lmp", "MCE": "energy", "MCC": "congestion", "MCL": "losses"})
        df = pivot

    df["market"]      = market
    df["data_source"] = "caiso_oasis"
    for col in ["lmp", "energy", "congestion", "losses"]:
        if col not in df.columns:
            df[col] = None

    keep = ["timestamp_utc", "node_id", "market", "lmp", "energy", "congestion", "losses", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def save_lmp(df: pl.DataFrame, market: str) -> None:
    """Persist LMP parquet to disk."""
    out_dir = settings.parquet_dir / "lmp" / market.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    fname  = f"{ts_min}_{ts_max}.parquet"
    df.write_parquet(out_dir / fname)
    logger.info("Saved LMP parquet", market=market, path=str(out_dir / fname), rows=len(df))
    _upsert_lmp_db(df)


def _upsert_lmp_db(df: pl.DataFrame) -> None:
    from app.database.db import get_session, health_check
    if not health_check():
        return
    from sqlalchemy import text
    pdf = df.to_pandas()
    with get_session() as session:
        for _, row in pdf.iterrows():
            session.execute(
                text("""
                    INSERT INTO lmp_prices
                        (timestamp_utc, node_id, market, lmp, energy, congestion, losses, data_source)
                    VALUES (:ts, :node, :market, :lmp, :energy, :congestion, :losses, :source)
                    ON CONFLICT (timestamp_utc, node_id, market) DO UPDATE SET
                        lmp=EXCLUDED.lmp, energy=EXCLUDED.energy,
                        congestion=EXCLUDED.congestion, losses=EXCLUDED.losses,
                        data_source=EXCLUDED.data_source
                """),
                {"ts": row.get("timestamp_utc"), "node": row.get("node_id"),
                 "market": row.get("market"), "lmp": row.get("lmp"),
                 "energy": row.get("energy"), "congestion": row.get("congestion"),
                 "losses": row.get("losses"), "source": row.get("data_source", "unknown")},
            )
