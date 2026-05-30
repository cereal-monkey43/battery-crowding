"""
LightGBM spread decay classifier.
Target: 1 if abs_spread falls by >50% over next 1h when opportunity_score >= 1.5
"""
from __future__ import annotations

import pickle
from typing import Optional, Tuple

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from app.utils.config import settings
from app.utils.logging import logger

FEATURES = [
    "opportunity_score",
    "flexibility_exhaustion_score",
    "battery_synchronization_pressure",
    "congestion_persistence_24h",
    "net_load_ramp_1h",
    "renewable_oversupply_score",
    "recharge_scarcity_score",
    "hour_of_day",
    "day_of_week",
    "spread_visibility",
    "congestion_z_24h",
    "battery_charge_pressure",
    "battery_discharge_pressure",
    "executable_flexibility_score",
    "abs_spread",
]

MODEL_PATH = settings.model_dir / "lgbm_spread_decay.pkl"


def build_target(df: pl.DataFrame) -> np.ndarray:
    """
    y=1 if abs_spread falls by >50% within next 1h
    and opportunity_score >= 1.5 at that point.
    """
    if "spread_decay_1h" not in df.columns or "abs_spread" not in df.columns:
        return np.zeros(len(df))

    abs_spread = df["abs_spread"].to_numpy().astype(float)
    decay_1h = df["spread_decay_1h"].to_numpy().astype(float)
    opp = df["opportunity_score"].to_numpy().astype(float) if "opportunity_score" in df.columns else np.zeros(len(df))

    pct_decay = np.where(abs_spread > 1e-6, decay_1h / abs_spread, 0.0)
    target = ((pct_decay > 0.50) & (opp >= 1.5)).astype(int)
    return target


def train(df: pl.DataFrame) -> lgb.LGBMClassifier:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training spread decay classifier")

    feat_cols = [c for c in FEATURES if c in df.columns]
    X = df.select(feat_cols).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    y = build_target(df)

    valid_mask = ~np.isnan(y)
    X, y = X[valid_mask], y[valid_mask]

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

    logger.info("Spread decay CV AUC", mean=np.mean(aucs), std=np.std(aucs))

    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": model, "features": feat_cols}, f)
    logger.info("Spread decay model saved", path=str(MODEL_PATH))

    return model


def predict_proba(df: pl.DataFrame, model_obj: Optional[dict] = None) -> np.ndarray:
    if model_obj is None:
        with open(MODEL_PATH, "rb") as f:
            model_obj = pickle.load(f)

    model = model_obj["model"]
    feat_cols = model_obj["features"]
    available = [c for c in feat_cols if c in df.columns]
    X = df.select(available).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    return model.predict_proba(X)[:, 1]


def feature_importance(model_obj: Optional[dict] = None) -> pl.DataFrame:
    if model_obj is None:
        with open(MODEL_PATH, "rb") as f:
            model_obj = pickle.load(f)
    model = model_obj["model"]
    feats = model_obj["features"]
    return pl.DataFrame({
        "feature": feats,
        "importance": model.feature_importances_.tolist(),
    }).sort("importance", descending=True)


if __name__ == "__main__":
    features_path = settings.parquet_dir / "node_features" / "latest.parquet"
    if features_path.exists():
        df = pl.read_parquet(features_path)
        train(df)
    else:
        logger.error("No node features found. Run feature pipeline first.")
