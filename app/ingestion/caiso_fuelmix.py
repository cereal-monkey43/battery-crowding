"""CAISO generation fuel mix ingestion (solar, wind, battery, etc.).
GridStatus dataset: caiso_fuel_mix
Confirmed columns: interval_start_utc, solar, wind, geothermal, biomass, biogas,
                   small_hydro, coal, nuclear, natural_gas, large_hydro, batteries,
                   imports, other
"""
from __future__ import annotations

import pandas as pd
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from app.utils.config import settings
from app.utils.logging import logger


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=30))
def fetch_fuelmix(start: str, end: str) -> pl.DataFrame:
    """Fetch CAISO fuel mix. Tries GridStatus first, falls back to OASIS."""
    if not settings.gridstatus_api_key:
        raise RuntimeError("GRIDSTATUS_API_KEY not set")
    try:
        return _fetch_fuelmix_gridstatus(start, end)
    except Exception as e:
        logger.warning("GridStatus fuelmix failed", error=str(e))
        return _fetch_fuelmix_oasis(start, end)


def _fetch_fuelmix_gridstatus(start: str, end: str) -> pl.DataFrame:
    import gridstatusio as gs
    client = gs.GridStatusClient(api_key=settings.gridstatus_api_key)
    logger.info("Fetching fuel mix from GridStatus", start=start, end=end)
    df = client.get_dataset(dataset="caiso_fuel_mix", start=start, end=end)
    return _normalize_fuelmix_gs(df)


def _normalize_fuelmix_gs(df: pd.DataFrame) -> pl.DataFrame:
    """Normalize GridStatus fuel mix (lowercase column names, MW values)."""
    df = df.copy()
    # GridStatus returns lowercase column names
    col_map = {
        "interval_start_utc": "timestamp_utc",
        "interval_start":     "timestamp_utc",
        "time":               "timestamp_utc",
        "solar":              "solar_mw",
        "wind":               "wind_mw",
        "batteries":          "battery_mw",    # positive = discharge, negative = charge
        "natural_gas":        "natural_gas_mw",
        "large_hydro":        "hydro_mw",
        "imports":            "imports_mw",
        "geothermal":         "geothermal_mw",
        "biomass":            "biomass_mw",
        "biogas":             "biogas_mw",
        "small_hydro":        "small_hydro_mw",
        "coal":               "coal_mw",
        "nuclear":            "nuclear_mw",
        "other":              "other_mw",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if "timestamp_utc" not in df.columns:
        raise ValueError(f"No timestamp column in fuelmix: {list(df.columns)}")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

    for col in ["solar_mw", "wind_mw", "battery_mw", "natural_gas_mw",
                "hydro_mw", "imports_mw"]:
        if col not in df.columns:
            df[col] = 0.0

    df["renewable_total_mw"] = (
        df.get("solar_mw", 0).fillna(0) + df.get("wind_mw", 0).fillna(0)
    )
    # battery_mw: positive = discharging (supplying grid), negative = charging
    df["battery_discharge_mw"] = df["battery_mw"].clip(lower=0)
    df["battery_charge_mw"]    = (-df["battery_mw"]).clip(lower=0)
    df["data_source"] = "gridstatus"

    keep = ["timestamp_utc", "solar_mw", "wind_mw", "battery_mw",
            "battery_charge_mw", "battery_discharge_mw",
            "natural_gas_mw", "hydro_mw", "imports_mw",
            "renewable_total_mw", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def _fetch_fuelmix_oasis(start: str, end: str) -> pl.DataFrame:
    import requests, zipfile, io
    start_dt = pd.Timestamp(start).strftime("%Y%m%dT00:00-0000")
    end_dt   = pd.Timestamp(end).strftime("%Y%m%dT23:59-0000")
    params = {
        "queryname": "ENE_SLRS", "market_run_id": "RTM",
        "startdatetime": start_dt, "enddatetime": end_dt,
        "version": 1, "resultformat": 6,
    }
    resp = requests.get(settings.caiso_oasis_url, params=params, timeout=120)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(csv_name) as f:
            df = pd.read_csv(f)
    return _normalize_fuelmix_oasis(df)


def _normalize_fuelmix_oasis(df: pd.DataFrame) -> pl.DataFrame:
    df = df.copy()
    if "INTERVALSTARTTIME_GMT" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["INTERVALSTARTTIME_GMT"], utc=True)
    elif "OPR_DT" in df.columns:
        df["timestamp_utc"] = pd.to_datetime(df["OPR_DT"], utc=True)

    fuel_col = "RENEWABLE_TYPE" if "RENEWABLE_TYPE" in df.columns else None
    mw_col   = "MW" if "MW" in df.columns else None

    if fuel_col and mw_col:
        pivot = df.pivot_table(
            index="timestamp_utc", columns=fuel_col, values=mw_col, aggfunc="sum"
        ).reset_index()
        pivot.columns.name = None
        pivot = pivot.rename(columns={
            "Solar": "solar_mw", "Wind": "wind_mw",
            "Geothermal": "geothermal_mw", "Biomass": "biomass_mw",
            "Biogas": "biogas_mw", "Small Hydro": "small_hydro_mw",
        })
        for col in ["solar_mw", "wind_mw"]:
            if col not in pivot.columns:
                pivot[col] = 0.0
        pivot["renewable_total_mw"] = pivot.get("solar_mw", 0) + pivot.get("wind_mw", 0)
        df = pivot

    for col in ["solar_mw", "wind_mw", "battery_mw", "battery_charge_mw",
                "battery_discharge_mw", "natural_gas_mw", "hydro_mw",
                "imports_mw", "renewable_total_mw"]:
        if col not in df.columns:
            df[col] = 0.0
    df["data_source"] = "caiso_oasis"

    keep = ["timestamp_utc", "solar_mw", "wind_mw", "battery_mw",
            "battery_charge_mw", "battery_discharge_mw",
            "natural_gas_mw", "hydro_mw", "imports_mw",
            "renewable_total_mw", "data_source"]
    return pl.from_pandas(df[[c for c in keep if c in df.columns]])


def save_fuelmix(df: pl.DataFrame) -> None:
    out_dir = settings.parquet_dir / "fuelmix"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    df.write_parquet(out_dir / f"{ts_min}_{ts_max}.parquet")
    logger.info("Saved fuelmix parquet", rows=len(df))
    _upsert_fuelmix_db(df)


def _upsert_fuelmix_db(df: pl.DataFrame) -> None:
    from app.database.db import get_session, health_check
    if not health_check():
        return
    from sqlalchemy import text
    pdf = df.to_pandas()
    with get_session() as session:
        for _, row in pdf.iterrows():
            session.execute(
                text("""
                    INSERT INTO generation_mix
                        (timestamp_utc, solar_mw, wind_mw, battery_mw, natural_gas_mw,
                         hydro_mw, imports_mw, renewable_total_mw)
                    VALUES (:ts, :solar, :wind, :battery, :gas, :hydro, :imports, :ren_total)
                    ON CONFLICT (timestamp_utc) DO UPDATE SET
                        solar_mw=EXCLUDED.solar_mw, wind_mw=EXCLUDED.wind_mw,
                        battery_mw=EXCLUDED.battery_mw, natural_gas_mw=EXCLUDED.natural_gas_mw,
                        hydro_mw=EXCLUDED.hydro_mw, imports_mw=EXCLUDED.imports_mw,
                        renewable_total_mw=EXCLUDED.renewable_total_mw
                """),
                {"ts": row.get("timestamp_utc"), "solar": row.get("solar_mw"),
                 "wind": row.get("wind_mw"), "battery": row.get("battery_mw"),
                 "gas": row.get("natural_gas_mw"), "hydro": row.get("hydro_mw"),
                 "imports": row.get("imports_mw"), "ren_total": row.get("renewable_total_mw")},
            )
