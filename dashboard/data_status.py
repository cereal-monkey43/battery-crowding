"""
Data status and lineage detection for the FlexTrap dashboard.
Reads parquet store metadata — no API calls, no synthetic detection.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import polars as pl

from app.utils.config import settings


@dataclass
class DatasetInfo:
    name: str
    exists: bool
    rows: int = 0
    date_min: str = ""
    date_max: str = ""
    source: str = ""
    missingness_pct: float = 0.0
    last_modified: str = ""


@dataclass
class DataStatus:
    mode: str                          # "REAL_CAISO" | "NO_DATA"
    source_label: str
    date_min: str
    date_max: str
    latest_timestamp: str
    node_count: int
    row_counts: Dict[str, int]
    missingness: Dict[str, float]
    datasets: List[DatasetInfo]
    db_mode: str                       # "timescaledb" | "parquet"
    db_connected: bool
    last_ingestion_time: str
    validation_status: str
    mode_color: str = "#00e396"        # green for real data


def _load_dir(path: Path) -> pl.DataFrame:
    if not path.exists():
        return pl.DataFrame()
    if path.is_file():
        return pl.read_parquet(path)
    files = sorted(path.glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in files], how="diagonal")


def _dataset_info(name: str, path: Path) -> DatasetInfo:
    """Inspect a parquet path and return metadata."""
    if not path.exists():
        return DatasetInfo(name=name, exists=False)
    if path.is_dir() and not any(path.glob("*.parquet")):
        return DatasetInfo(name=name, exists=False)

    try:
        df = _load_dir(path) if path.is_dir() else pl.read_parquet(path)
        if df.is_empty():
            return DatasetInfo(name=name, exists=False)

        ts_col = next((c for c in ["timestamp_utc", "ts"] if c in df.columns), None)
        source = ""
        if "data_source" in df.columns:
            srcs = df["data_source"].drop_nulls().unique().to_list()
            source = srcs[0] if srcs else ""

        numeric = [c for c, t in zip(df.columns, df.dtypes)
                   if t in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)]
        miss_pct = 0.0
        if numeric:
            total = len(df) * len(numeric)
            nulls = sum(df.select([pl.col(c).is_null().sum() for c in numeric]).row(0))
            miss_pct = 100 * nulls / max(total, 1)

        if path.is_dir():
            files = sorted(path.glob("*.parquet"))
            mtime = max((f.stat().st_mtime for f in files), default=0)
        else:
            mtime = path.stat().st_mtime
        last_mod = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        return DatasetInfo(
            name=name, exists=True, rows=len(df),
            date_min=str(df[ts_col].min())[:10] if ts_col else "",
            date_max=str(df[ts_col].max())[:10] if ts_col else "",
            source=source,
            missingness_pct=round(miss_pct, 2),
            last_modified=last_mod,
        )
    except Exception as e:
        return DatasetInfo(name=name, exists=True, rows=-1,
                           source="error", last_modified=str(e))


def get_status() -> DataStatus:
    """
    Inspect the parquet store and return current data status.
    Not cached — always reflects current parquet state.
    """
    pq = settings.parquet_dir

    rt_info = _dataset_info("rt_lmp",      pq / "lmp" / "rtm")
    da_info = _dataset_info("da_lmp",      pq / "lmp" / "dam")
    fm_info = _dataset_info("fuelmix",     pq / "fuelmix")
    ld_info = _dataset_info("load",        pq / "load")
    bt_info = _dataset_info("batteries",   pq / "batteries")
    cu_info = _dataset_info("curtailment", pq / "curtailment")
    ft_info = _dataset_info("features",    pq / "node_features" / "latest.parquet")
    bk_info = _dataset_info("backtest",    pq / "backtest"      / "latest.parquet")
    fn_info = _dataset_info("findings",    pq / "findings"      / "latest.parquet")

    datasets = [rt_info, da_info, fm_info, ld_info, bt_info, cu_info, ft_info, bk_info, fn_info]

    node_count = 0
    date_min = date_max = latest_ts = ""
    if rt_info.exists and rt_info.rows > 0:
        try:
            rt_df = _load_dir(pq / "lmp" / "rtm")
            if "node_id" in rt_df.columns:
                node_count = rt_df["node_id"].n_unique()
            date_min  = rt_info.date_min
            date_max  = rt_info.date_max
            latest_ts = str(rt_df["timestamp_utc"].max())[:16] if "timestamp_utc" in rt_df.columns else ""
        except Exception:
            pass

    has_real   = rt_info.exists and rt_info.rows >= 100
    mode       = "REAL_CAISO" if has_real else "NO_DATA"
    mode_color = "#00e396" if has_real else "#ff4560"

    source_label = rt_info.source or "gridstatus"
    if source_label == "gridstatus":
        source_label = "GridStatus/CAISO"
    elif source_label == "caiso_oasis":
        source_label = "CAISO OASIS"

    try:
        from app.database.db import health_check
        db_ok = health_check()
    except Exception:
        db_ok = False
    db_mode = "timescaledb" if db_ok else "parquet"

    mtimes = [
        info.last_modified for info in [rt_info, da_info, fm_info, ld_info]
        if info.last_modified and "error" not in info.last_modified.lower()
    ]
    last_ingest = max(mtimes) if mtimes else "never"

    validation_status = "no data"
    if has_real:
        try:
            from app.ingestion.data_validator import validate
            vr = validate(raise_on_failure=False)
            validation_status = "passed" if vr.passed else f"failed: {vr.fatal_reason}"
        except Exception as e:
            validation_status = f"error: {e}"

    return DataStatus(
        mode=mode,
        source_label=source_label,
        date_min=date_min,
        date_max=date_max,
        latest_timestamp=latest_ts,
        node_count=node_count,
        row_counts={d.name: d.rows for d in datasets},
        missingness={d.name: d.missingness_pct for d in datasets},
        datasets=datasets,
        db_mode=db_mode,
        db_connected=db_ok,
        last_ingestion_time=last_ingest,
        validation_status=validation_status,
        mode_color=mode_color,
    )
