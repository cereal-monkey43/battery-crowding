"""
HMM regime discovery model.
Trains a Gaussian HMM on core flexibility features and compares
hidden states against rule-based regime labels.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import polars as pl
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

from app.utils.config import settings
from app.utils.logging import logger

HMM_FEATURES = [
    "da_rt_spread",
    "congestion_component",
    "spread_visibility",
    "net_load_ramp_1h",
    "renewable_oversupply_score",
    "battery_synchronization_pressure",
    "recharge_scarcity_score",
    "executable_flexibility_score",
    "flexibility_exhaustion_score",
]

MODEL_PATH = settings.model_dir / "hmm_regime.pkl"
SCALER_PATH = settings.model_dir / "hmm_scaler.pkl"


def train(
    df: pl.DataFrame,
    n_components: int = 6,
    n_iter: int = 200,
    covariance_type: str = "diag",
    random_state: int = 42,
) -> tuple[GaussianHMM, StandardScaler]:
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Training HMM", n_components=n_components)

    feat_cols = [c for c in HMM_FEATURES if c in df.columns]
    X = df.select(feat_cols).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    hmm = GaussianHMM(
        n_components=n_components,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        verbose=False,
    )
    hmm.fit(X_scaled)
    logger.info("HMM converged", log_likelihood=hmm.score(X_scaled))

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(hmm, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)

    logger.info("HMM saved", path=str(MODEL_PATH))
    return hmm, scaler


def predict(df: pl.DataFrame, hmm: Optional[GaussianHMM] = None, scaler: Optional[StandardScaler] = None) -> np.ndarray:
    if hmm is None:
        with open(MODEL_PATH, "rb") as f:
            hmm = pickle.load(f)
    if scaler is None:
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

    feat_cols = [c for c in HMM_FEATURES if c in df.columns]
    X = df.select(feat_cols).to_pandas().values.astype(float)
    X = np.nan_to_num(X, nan=0.0)
    X_scaled = scaler.transform(X)
    return hmm.predict(X_scaled)


def get_transition_matrix(hmm: GaussianHMM) -> np.ndarray:
    return hmm.transmat_


def get_regime_persistence(hmm: GaussianHMM, X_scaled: np.ndarray) -> dict:
    states = hmm.predict(X_scaled)
    persistence = {}
    for state in range(hmm.n_components):
        state_runs = []
        current_run = 0
        for s in states:
            if s == state:
                current_run += 1
            else:
                if current_run > 0:
                    state_runs.append(current_run)
                current_run = 0
        if current_run > 0:
            state_runs.append(current_run)
        persistence[state] = {
            "mean_duration": np.mean(state_runs) if state_runs else 0,
            "median_duration": np.median(state_runs) if state_runs else 0,
            "count": len(state_runs),
        }
    return persistence


def compare_with_rule_based(hmm_states: np.ndarray, rule_regimes: np.ndarray) -> pl.DataFrame:
    """Confusion matrix between HMM states and rule-based regimes."""
    import pandas as pd
    df = pd.DataFrame({"hmm_state": hmm_states, "rule_regime": rule_regimes})
    crosstab = pd.crosstab(df["hmm_state"], df["rule_regime"])
    return pl.from_pandas(crosstab.reset_index())


if __name__ == "__main__":
    from app.features.base import load_parquet_dir
    features_path = settings.parquet_dir / "node_features" / "latest.parquet"
    if features_path.exists():
        df = pl.read_parquet(features_path)
        hmm, scaler = train(df)
        states = predict(df, hmm, scaler)
        logger.info("HMM states", unique=np.unique(states, return_counts=True))
    else:
        logger.error("No node features found. Run feature pipeline first.")
