from fastapi import APIRouter
from app.database.db import health_check

router = APIRouter()


@router.get("/health")
async def health():
    db_ok = health_check()
    return {
        "status": "ok",
        "database": "connected" if db_ok else "disconnected",
        "storage_mode": "timescaledb" if db_ok else "parquet",
        "note": (
            None if db_ok else
            "TimescaleDB not reachable — running in parquet-file mode. "
            "Start `docker-compose up db` to enable persistent storage."
        ),
    }


@router.get("/data/status")
async def data_status():
    """Data lineage — real CAISO source, date range, and quality metrics for every dataset."""
    from pathlib import Path
    import polars as pl
    from app.utils.config import settings

    def _dataset(name: str, path: Path, source_override: str = "") -> dict:
        if not path.exists():
            return {"name": name, "exists": False}
        try:
            if path.is_dir():
                files = sorted(path.glob("*.parquet"))
                if not files:
                    return {"name": name, "exists": False}
                df = pl.concat([pl.read_parquet(f) for f in files[:4]], how="diagonal")
            else:
                if not path.exists():
                    return {"name": name, "exists": False}
                df = pl.read_parquet(path)

            ts_col = next((c for c in ["timestamp_utc", "ts"] if c in df.columns), None)
            src    = source_override
            if not src and "data_source" in df.columns:
                srcs = df["data_source"].drop_nulls().unique().to_list()
                src  = srcs[0] if srcs else "unknown"

            numeric = [c for c, t in zip(df.columns, df.dtypes)
                       if t in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)]
            miss_pct = 0.0
            if numeric:
                total = len(df) * len(numeric)
                nulls = sum(df.select([pl.col(c).is_null().sum() for c in numeric]).row(0))
                miss_pct = round(100 * nulls / max(total, 1), 2)

            node_count = 0
            if "node_id" in df.columns:
                node_count = df["node_id"].n_unique()

            return {
                "name": name,
                "exists": True,
                "rows": len(df),
                "date_min": str(df[ts_col].min())[:10] if ts_col else None,
                "date_max": str(df[ts_col].max())[:10] if ts_col else None,
                "source": src or "derived",
                "node_count": node_count,
                "missingness_pct": miss_pct,
            }
        except Exception as e:
            return {"name": name, "exists": True, "error": str(e)}

    pq = settings.parquet_dir
    datasets = [
        _dataset("rt_lmp",       pq / "lmp" / "rtm"),
        _dataset("da_lmp",       pq / "lmp" / "dam"),
        _dataset("fuelmix",      pq / "fuelmix"),
        _dataset("load",         pq / "load"),
        _dataset("curtailment",  pq / "curtailment"),
        _dataset("batteries",    pq / "batteries"),
        _dataset("node_features",pq / "node_features" / "latest.parquet", source_override="derived"),
        _dataset("backtest",     pq / "backtest"      / "latest.parquet", source_override="derived"),
        _dataset("findings",     pq / "findings"      / "latest.parquet", source_override="derived"),
    ]

    rt  = next((d for d in datasets if d["name"] == "rt_lmp"), {})
    has_real = rt.get("exists") and rt.get("rows", 0) >= 100

    db_ok = health_check()

    # Validation status
    validation = {"status": "no_data"}
    if has_real:
        try:
            from app.ingestion.data_validator import validate
            vr = validate(raise_on_failure=False)
            validation = {
                "status": "passed" if vr.passed else "failed",
                "fatal_reason": vr.fatal_reason if not vr.passed else None,
                "table_summary": {
                    name: {"ok": r.ok, "rows": r.rows, "warnings": r.warnings}
                    for name, r in vr.tables.items()
                },
            }
        except Exception as e:
            validation = {"status": "error", "detail": str(e)}

    return {
        "data_mode":      "REAL_CAISO" if has_real else "NO_DATA",
        "storage_mode":   "timescaledb" if db_ok else "parquet",
        "db_connected":   db_ok,
        "datasets":       datasets,
        "validation":     validation,
    }
