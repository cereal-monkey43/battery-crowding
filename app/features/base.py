"""
Feature pipeline orchestrator. Loads raw data from Parquet/DB,
runs all feature modules in order, and writes node_features table.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import polars as pl

from app.features import (
    lmp_features,
    spread_features,
    congestion_features,
    ramp_features,
    renewable_features,
    battery_pressure_features,
    flexibility_features,
    executability_features,
    regime_features,
)
from app.utils.config import settings
from app.utils.logging import logger
from app.utils.time import infer_freq_minutes


def load_lmp_parquet(market: str = "RTM") -> pl.DataFrame:
    p = settings.parquet_dir / "lmp" / market.lower()
    if not p.exists():
        logger.warning("No LMP parquet found", path=str(p))
        return pl.DataFrame()
    files = list(p.glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in sorted(files)])


def load_parquet_dir(subdir: str) -> pl.DataFrame:
    p = settings.parquet_dir / subdir
    if not p.exists():
        return pl.DataFrame()
    files = list(p.glob("*.parquet"))
    if not files:
        return pl.DataFrame()
    return pl.concat([pl.read_parquet(f) for f in sorted(files)])


def run_feature_pipeline(start: Optional[str] = None, end: Optional[str] = None) -> pl.DataFrame:
    logger.info("Loading raw data for feature pipeline")

    rt_lmp = load_lmp_parquet("RTM")
    da_lmp = load_lmp_parquet("DAM")
    fuelmix = load_parquet_dir("fuelmix")
    load_df = load_parquet_dir("load")
    curtailment = load_parquet_dir("curtailment")
    battery = load_parquet_dir("batteries")

    if rt_lmp.is_empty():
        logger.error("No RT LMP data found; cannot build features")
        return pl.DataFrame()

    if start:
        rt_lmp = rt_lmp.filter(pl.col("timestamp_utc") >= pl.lit(start).str.strptime(pl.Datetime))
    if end:
        rt_lmp = rt_lmp.filter(pl.col("timestamp_utc") <= pl.lit(end).str.strptime(pl.Datetime))

    freq_min = infer_freq_minutes(rt_lmp)
    logger.info("Inferred data frequency", freq_minutes=freq_min)

    all_node_dfs = []
    for node_id in rt_lmp["node_id"].unique().to_list():
        try:
            node_df = _build_node_features(
                node_id=node_id,
                rt_lmp=rt_lmp.filter(pl.col("node_id") == node_id),
                da_lmp=da_lmp.filter(pl.col("node_id") == node_id) if not da_lmp.is_empty() else pl.DataFrame(),
                fuelmix=fuelmix,
                load_df=load_df,
                curtailment=curtailment,
                battery=battery,
                freq_min=freq_min,
            )
            all_node_dfs.append(node_df)
        except Exception as e:
            logger.error("Feature pipeline failed for node", node=node_id, error=str(e))

    if not all_node_dfs:
        return pl.DataFrame()

    result = pl.concat(all_node_dfs)
    _save_node_features(result)
    return result


def _build_node_features(
    node_id: str,
    rt_lmp: pl.DataFrame,
    da_lmp: pl.DataFrame,
    fuelmix: pl.DataFrame,
    load_df: pl.DataFrame,
    curtailment: pl.DataFrame,
    battery: pl.DataFrame,
    freq_min: int,
) -> pl.DataFrame:
    logger.info("Building features", node=node_id)

    df = lmp_features.compute(rt_lmp, da_lmp, freq_min)
    df = spread_features.compute(df, freq_min)
    df = congestion_features.compute(df, freq_min)

    def _drop_meta(frame: pl.DataFrame) -> pl.DataFrame:
        """Drop metadata columns that clash on join."""
        drop = [c for c in ["data_source", "node_id"] if c in frame.columns]
        return frame.drop(drop) if drop else frame

    if not fuelmix.is_empty():
        df = df.join(_drop_meta(fuelmix).sort("timestamp_utc"), on="timestamp_utc", how="left")

    if not load_df.is_empty():
        df = df.join(_drop_meta(load_df).sort("timestamp_utc"), on="timestamp_utc", how="left")

    if not curtailment.is_empty():
        df = df.join(_drop_meta(curtailment).sort("timestamp_utc"), on="timestamp_utc", how="left")

    if not battery.is_empty():
        df = df.join(_drop_meta(battery).sort("timestamp_utc"), on="timestamp_utc", how="left")

    df = ramp_features.compute(df, freq_min)
    df = renewable_features.compute(df, freq_min)
    df = battery_pressure_features.compute(df, freq_min)
    df = flexibility_features.compute(df, freq_min)
    df = executability_features.compute(df)
    df = regime_features.classify(df)

    df = df.with_columns(pl.lit(node_id).alias("node_id"))
    return df


def _save_node_features(df: pl.DataFrame) -> None:
    out_dir = settings.parquet_dir / "node_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_dir / "latest.parquet")
    logger.info("Saved node features", rows=len(df))

    try:
        from app.database.db import get_session
        from sqlalchemy import text
        _upsert_features_db(df)
    except Exception as e:
        logger.warning("DB upsert failed, parquet only", error=str(e))


def _upsert_features_db(df: pl.DataFrame) -> None:
    from app.database.db import get_session
    from sqlalchemy import text

    cols = [c for c in df.columns if c not in ("timestamp_utc", "node_id")]
    pdf = df.to_pandas()

    with get_session() as session:
        for _, row in pdf.iterrows():
            vals = {c: row.get(c) for c in cols}
            vals["ts"] = row["timestamp_utc"]
            vals["node"] = row["node_id"]

            set_clause = ", ".join(f"{c} = :{c}" for c in cols)
            col_clause = ", ".join(cols)
            param_clause = ", ".join(f":{c}" for c in cols)

            session.execute(
                text(
                    f"""
                    INSERT INTO node_features (timestamp_utc, node_id, {col_clause})
                    VALUES (:ts, :node, {param_clause})
                    ON CONFLICT (timestamp_utc, node_id) DO UPDATE SET {set_clause}
                    """
                ),
                vals,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start")
    parser.add_argument("--end")
    args = parser.parse_args()
    run_feature_pipeline(args.start, args.end)
