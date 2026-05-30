"""
Node-hub topology features.
Computes node vs hub spread divergence and hub reference prices.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from app.utils.config import settings
from app.utils.math import rolling_zscore_np


def compute_node_hub_spread(
    node_df: pl.DataFrame,
    hub_df: pl.DataFrame,
    hub_node_id: str,
) -> pl.DataFrame:
    hub_prices = hub_df.filter(pl.col("node_id") == hub_node_id).select([
        "timestamp_utc",
        pl.col("rt_lmp").alias("hub_rt_lmp"),
        pl.col("da_lmp").alias("hub_da_lmp"),
    ])

    df = node_df.join(hub_prices, on="timestamp_utc", how="left")

    node_rt = df["rt_lmp"].to_numpy().astype(float) if "rt_lmp" in df.columns else np.zeros(len(df))
    hub_rt = df["hub_rt_lmp"].to_numpy().astype(float) if "hub_rt_lmp" in df.columns else np.zeros(len(df))

    node_hub_spread = node_rt - hub_rt
    w = min(288, len(df) // 2)
    node_hub_z = rolling_zscore_np(node_hub_spread, w) if w > 1 else np.zeros(len(df))

    df = df.with_columns([
        pl.lit(hub_node_id).alias("hub_node_id"),
        pl.Series("node_hub_spread", node_hub_spread),
        pl.Series("node_hub_spread_z", node_hub_z),
    ])

    return df
