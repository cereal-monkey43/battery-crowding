"""
Pre-feature data validation. Checks that ingested CAISO data meets
minimum quality standards before the feature pipeline runs.
Raises DataValidationError with a precise reason on any failure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import polars as pl

from app.utils.config import settings
from app.utils.logging import logger


class DataValidationError(RuntimeError):
    """Raised when ingested data does not meet quality standards."""


@dataclass
class TableReport:
    name: str
    exists: bool
    rows: int = 0
    nodes: int = 0
    date_min: str = ""
    date_max: str = ""
    missingness_pct: float = 0.0
    duplicate_ts_count: int = 0
    sources: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    ok: bool = True


@dataclass
class ValidationReport:
    passed: bool
    tables: Dict[str, TableReport]
    fatal_reason: str = ""

    def summary(self) -> str:
        lines = [f"Validation {'PASSED' if self.passed else 'FAILED'}"]
        if self.fatal_reason:
            lines.append(f"  FATAL: {self.fatal_reason}")
        for name, r in self.tables.items():
            status = "OK" if r.ok else "FAIL"
            lines.append(
                f"  [{status}] {name}: rows={r.rows}, nodes={r.nodes}, "
                f"date={r.date_min}..{r.date_max}, "
                f"missing={r.missingness_pct:.1f}%, dups={r.duplicate_ts_count}"
            )
            for w in r.warnings:
                lines.append(f"    WARN: {w}")
        return "\n".join(lines)


def _load_parquet_dir(path: Path) -> pl.DataFrame:
    """Load all parquet files in a directory into one DataFrame."""
    if not path.exists():
        return pl.DataFrame()
    if path.is_file():
        return pl.read_parquet(path)
    files = sorted(path.glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    frames = [pl.read_parquet(f) for f in files]
    return pl.concat(frames, how="diagonal")


def _check_table(
    name: str,
    df: pl.DataFrame,
    ts_col: str = "timestamp_utc",
    min_rows: int = 100,
    node_col: str | None = None,
    min_nodes: int = 0,
    max_missing_pct: float = 20.0,
) -> TableReport:
    report = TableReport(name=name, exists=not df.is_empty())

    if df.is_empty():
        report.ok = False
        report.warnings.append("No data found")
        return report

    report.rows = len(df)
    if ts_col in df.columns:
        ts = df[ts_col]
        report.date_min = str(ts.min())[:10]
        report.date_max = str(ts.max())[:10]
        # Duplicate timestamps (per-node for node tables)
        if node_col and node_col in df.columns:
            dup_count = (
                df.group_by([ts_col, node_col]).len()
                .filter(pl.col("len") > 1).shape[0]
            )
        else:
            dup_count = df[ts_col].is_duplicated().sum()
        report.duplicate_ts_count = int(dup_count)
        if dup_count > 0:
            report.warnings.append(f"{dup_count} duplicate timestamps")

    if node_col and node_col in df.columns:
        report.nodes = df[node_col].n_unique()
        if report.nodes < min_nodes:
            report.warnings.append(
                f"Only {report.nodes} nodes (expected >= {min_nodes})"
            )

    # Missingness
    numeric_cols = [c for c, t in zip(df.columns, df.dtypes)
                    if t in (pl.Float64, pl.Float32, pl.Int64, pl.Int32)]
    if numeric_cols:
        null_pct = df.select([pl.col(c).is_null() for c in numeric_cols])
        total_cells = len(df) * len(numeric_cols)
        null_cells  = sum(null_pct.sum().row(0))
        report.missingness_pct = 100 * null_cells / max(total_cells, 1)
        if report.missingness_pct > max_missing_pct:
            report.warnings.append(
                f"High missingness: {report.missingness_pct:.1f}% > {max_missing_pct}%"
            )

    if "data_source" in df.columns:
        report.sources = df["data_source"].drop_nulls().unique().to_list()

    if report.rows < min_rows:
        report.ok = False
        report.warnings.append(f"Only {report.rows} rows (min {min_rows})")

    if report.warnings and report.ok:
        report.ok = True  # warnings don't fail a table unless rows < min

    return report


def validate(raise_on_failure: bool = True) -> ValidationReport:
    """
    Run all validation checks on the current parquet store.
    Returns a ValidationReport. Raises DataValidationError if raise_on_failure=True
    and validation did not pass.
    """
    pq = settings.parquet_dir
    tables: Dict[str, TableReport] = {}

    # RT LMP (primary — must pass)
    rt_df = _load_parquet_dir(pq / "lmp" / "rtm")
    tables["rt_lmp"] = _check_table(
        "rt_lmp", rt_df,
        node_col="node_id", min_nodes=3,
        min_rows=5_000,   # ~6 nodes × 288 intervals × ~3 days minimum
        max_missing_pct=10.0,
    )

    # DA LMP (required)
    da_df = _load_parquet_dir(pq / "lmp" / "dam")
    tables["da_lmp"] = _check_table(
        "da_lmp", da_df,
        node_col="node_id", min_nodes=3,
        min_rows=500,
        max_missing_pct=10.0,
    )

    # Fuel mix (required for renewable/battery features)
    fm_df = _load_parquet_dir(pq / "fuelmix")
    tables["fuelmix"] = _check_table(
        "fuelmix", fm_df,
        min_rows=200, max_missing_pct=15.0,
    )

    # Load (optional — warn if missing)
    load_df = _load_parquet_dir(pq / "load")
    tables["load"] = _check_table(
        "load", load_df,
        min_rows=0, max_missing_pct=15.0,
    )

    # Batteries (optional)
    bat_df = _load_parquet_dir(pq / "batteries")
    tables["batteries"] = _check_table(
        "batteries", bat_df,
        min_rows=0, max_missing_pct=20.0,
    )

    # Curtailment (optional)
    cur_df = _load_parquet_dir(pq / "curtailment")
    tables["curtailment"] = _check_table(
        "curtailment", cur_df,
        min_rows=0, max_missing_pct=20.0,
    )

    # Fatal checks: RT and DA LMP must pass
    fatal = ""
    if not tables["rt_lmp"].ok:
        fatal = (
            f"RT LMP validation failed: "
            f"{'; '.join(tables['rt_lmp'].warnings) or 'no data'}"
        )
    elif not tables["da_lmp"].ok:
        fatal = (
            f"DA LMP validation failed: "
            f"{'; '.join(tables['da_lmp'].warnings) or 'no data'}"
        )

    passed = not bool(fatal)
    report = ValidationReport(passed=passed, tables=tables, fatal_reason=fatal)
    logger.info("Data validation complete", passed=passed, fatal=fatal or "none")

    if not passed and raise_on_failure:
        raise DataValidationError(
            f"Data validation failed — {fatal}\n\n{report.summary()}"
        )

    return report
