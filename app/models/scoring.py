"""
Score all nodes using trained models.
Writes model_predictions table and updates node_features with model probs.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import polars as pl

from app.models import lightgbm_spread_decay, lightgbm_spread_reversal, lightgbm_non_executability
from app.utils.config import settings
from app.utils.logging import logger

MODEL_VERSION = "v1"


def score_all(df: pl.DataFrame) -> pl.DataFrame:
    logger.info("Scoring with all models", rows=len(df))

    prob_decay = _safe_predict(lightgbm_spread_decay.predict_proba, df)
    prob_reversal = _safe_predict(lambda d: lightgbm_spread_reversal.predict_proba(d, "1h"), df)
    prob_non_exec = _safe_predict(lightgbm_non_executability.predict_proba, df)

    expected_capture = 1.0 - 0.5 * prob_decay - 0.5 * prob_reversal

    preds = df.select(["timestamp_utc", "node_id"]).with_columns([
        pl.Series("prob_spread_decay_1h", prob_decay),
        pl.Series("prob_spread_reversal_1h", prob_reversal),
        pl.Series("prob_non_executable", prob_non_exec),
        pl.Series("expected_capture_ratio", expected_capture),
        pl.lit(MODEL_VERSION).alias("model_version"),
    ])

    _save_predictions(preds)
    return preds


def _safe_predict(fn, df: pl.DataFrame) -> np.ndarray:
    try:
        return fn(df)
    except Exception as e:
        logger.warning("Model prediction failed", error=str(e))
        return np.zeros(len(df))


def _save_predictions(preds: pl.DataFrame) -> None:
    out_dir = settings.parquet_dir / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    preds.write_parquet(out_dir / "latest.parquet")

    try:
        from app.database.db import get_session
        from sqlalchemy import text

        pdf = preds.to_pandas()
        with get_session() as session:
            for _, row in pdf.iterrows():
                session.execute(
                    text(
                        """
                        INSERT INTO model_predictions
                            (timestamp_utc, node_id, prob_spread_decay_1h, prob_spread_reversal_1h,
                             prob_non_executable, expected_capture_ratio, model_version)
                        VALUES (:ts, :node, :decay, :reversal, :non_exec, :capture, :version)
                        ON CONFLICT (timestamp_utc, node_id, model_version) DO UPDATE SET
                            prob_spread_decay_1h = EXCLUDED.prob_spread_decay_1h,
                            prob_spread_reversal_1h = EXCLUDED.prob_spread_reversal_1h,
                            prob_non_executable = EXCLUDED.prob_non_executable,
                            expected_capture_ratio = EXCLUDED.expected_capture_ratio
                        """
                    ),
                    {
                        "ts": row["timestamp_utc"],
                        "node": row["node_id"],
                        "decay": row["prob_spread_decay_1h"],
                        "reversal": row["prob_spread_reversal_1h"],
                        "non_exec": row["prob_non_executable"],
                        "capture": row["expected_capture_ratio"],
                        "version": row["model_version"],
                    },
                )
    except Exception as e:
        logger.warning("DB prediction save failed, parquet only", error=str(e))
