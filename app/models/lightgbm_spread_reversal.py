"""
LightGBM spread reversal classifier.
Target: 1 if sign(da_rt_spread) flips within 1h when opportunity_score >= 1.5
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
    "battery_synchronization_pressure",
    "congestion_persistence_24h",
    "net_load_ramp_1h",
    "renewable_oversupply_score",
    "recharge_scarcity_score",
    "spread_visibility",
    "da_rt_spread",
    "abs_spread",
    "congestion_z_24h",
    "hour_of_day",
    "day_of_week",
    "battery_charge_pressure",
    "battery_discharge_pressure",
    "executable_flexibility_score",
]

MODEL_PATH_1H = settings.model_dir / "lgbm_spread_reversal_1h.pkl"
MODEL_PATH_3H = settings.model_dir / "lgbm_spread_reversal_3h.pkl"


def build_target(df: pl.DataFrame, horizon: str = "1h") -> np.ndarray:
    col = f"spread_reversal_{horizon}"
    opp_col = "opportunity_score"

    if col not in df.columns:
        return np.zeros(len(df))

    reversal = df[col].to_numpy().astype(float)
    opp = df[opp_col].to_numpy().astype(float) if opp_col in df.columns else np.zeros(len(df))

    return ((reversal == 1) & (opp >= 1.5)).astype(int)


def _train_horizon(df: pl.DataFrame, horizon: str, model_path: str) -> lgb.LGBMClassifier:
    logger.info("Training spread reversal classifier", horizon=horizon)
    feat_cols = [c for c in FEATURES if c in df.columns]
    X = df.select(feat_cols).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    y = build_target(df, horizon)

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

    logger.info("Reversal CV AUC", horizon=horizon, mean=np.mean(aucs) if aucs else 0)
    model.fit(X, y)

    with open(model_path, "wb") as f:
        pickle.dump({"model": model, "features": feat_cols, "horizon": horizon}, f)
    return model


def train(df: pl.DataFrame) -> tuple:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    m1h = _train_horizon(df, "1h", MODEL_PATH_1H)
    m3h = _train_horizon(df, "3h", MODEL_PATH_3H)
    return m1h, m3h


def predict_proba(df: pl.DataFrame, horizon: str = "1h") -> np.ndarray:
    path = MODEL_PATH_1H if horizon == "1h" else MODEL_PATH_3H
    with open(path, "rb") as f:
        obj = pickle.load(f)
    feat_cols = obj["features"]
    X = df.select([c for c in feat_cols if c in df.columns]).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    return obj["model"].predict_proba(X)[:, 1]


if __name__ == "__main__":
    features_path = settings.parquet_dir / "node_features" / "latest.parquet"
    if features_path.exists():
        df = pl.read_parquet(features_path)
        train(df)
    else:
        logger.error("No node features found. Run feature pipeline first.")
