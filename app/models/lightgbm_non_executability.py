"""
LightGBM non-executability classifier.
Target: 1 if opportunity_score >= 1.5 but realized capture < 30% of apparent spread,
or if spread reversal occurs before dispatch.
"""
from __future__ import annotations

import pickle
from typing import Optional

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from app.utils.config import settings
from app.utils.logging import logger

FEATURES = [
    "opportunity_score",
    "flexibility_exhaustion_score",
    "executable_flexibility_score",
    "executability_score",
    "regime",
    "battery_synchronization_pressure",
    "battery_charge_pressure",
    "battery_discharge_pressure",
    "congestion_persistence_24h",
    "congestion_z_24h",
    "recharge_scarcity_score",
    "net_load_ramp_1h",
    "renewable_oversupply_score",
    "spread_visibility",
    "abs_spread",
    "hour_of_day",
    "day_of_week",
    "convexity_score",
]

MODEL_PATH = settings.model_dir / "lgbm_non_executability.pkl"


def build_target(df: pl.DataFrame) -> np.ndarray:
    """
    Non-executable = spread reversal OR very low spread decay (spread collapses).
    Uses available labels; in production, backtest realized capture drives this.
    """
    n = len(df)
    opp = df["opportunity_score"].to_numpy().astype(float) if "opportunity_score" in df.columns else np.zeros(n)
    reversal = df["spread_reversal_1h"].to_numpy().astype(float) if "spread_reversal_1h" in df.columns else np.zeros(n)
    abs_spread = df["abs_spread"].to_numpy().astype(float) if "abs_spread" in df.columns else np.ones(n)
    decay = df["spread_decay_1h"].to_numpy().astype(float) if "spread_decay_1h" in df.columns else np.zeros(n)

    pct_decay = np.where(abs_spread > 1e-6, decay / abs_spread, 0.0)
    # Non-executable if: opportunity visible AND (reversal OR > 70% decay)
    target = ((opp >= 1.5) & ((reversal == 1) | (pct_decay > 0.70))).astype(int)
    return target


def train(df: pl.DataFrame) -> lgb.LGBMClassifier:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training non-executability classifier")

    feat_cols = [c for c in FEATURES if c in df.columns]
    X = df.select(feat_cols).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    y = build_target(df)

    valid = ~np.isnan(y)
    X, y = X[valid], y[valid]
    pos_rate = y.mean()
    scale_pos_weight = (1 - pos_rate) / (pos_rate + 1e-9)

    model = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    tscv = TimeSeriesSplit(n_splits=5)
    aucs = []
    for train_idx, val_idx in tscv.split(X):
        model.fit(X[train_idx], y[train_idx])
        proba = model.predict_proba(X[val_idx])[:, 1]
        if len(np.unique(y[val_idx])) > 1:
            aucs.append(roc_auc_score(y[val_idx], proba))

    logger.info("Non-executability CV AUC", mean=np.mean(aucs) if aucs else 0)
    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": feat_cols}, f)
    logger.info("Non-executability model saved")
    return model


def predict_proba(df: pl.DataFrame, model_obj: Optional[dict] = None) -> np.ndarray:
    if model_obj is None:
        with open(MODEL_PATH, "rb") as f:
            model_obj = pickle.load(f)
    feat_cols = model_obj["features"]
    X = df.select([c for c in feat_cols if c in df.columns]).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    return model_obj["model"].predict_proba(X)[:, 1]


if __name__ == "__main__":
    features_path = settings.parquet_dir / "node_features" / "latest.parquet"
    if features_path.exists():
        df = pl.read_parquet(features_path)
        train(df)
    else:
        logger.error("No node features found. Run feature pipeline first.")
