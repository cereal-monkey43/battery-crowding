"""Page 4: Regime Discovery."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import polars as pl
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Regime Discovery · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, data_status_bar, synthetic_warning,
    chart_layout, rgba,
    C_RED, C_ORANGE, C_GREEN, C_CYAN, C_GRAY,
    REGIME_COLORS, add_exhaustion_bands,
)
from dashboard.data_status import get_status
apply()

from app.utils.config import settings
from app.features.regime_features import REGIME_NAMES


@st.cache_data(ttl=300)
def load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


page_header("Regime Discovery", "Regime distribution, transition probabilities, and persistence")

features = load_features()
status   = get_status()
if features.is_empty():
    info_card("No feature data. Run <code>make ingest && make features</code>.")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Node**")
    nodes    = sorted(features["node_id"].unique().to_list())
    sel_node = st.selectbox("Node", nodes, label_visibility="collapsed")
    st.markdown("**Lookback**")
    lookback = st.select_slider(
        "Lookback", options=[96, 288, 576, 1152, 2016], value=576,
        format_func=lambda x: {96: "8h", 288: "1d", 576: "2d", 1152: "4d", 2016: "7d"}[x],
        label_visibility="collapsed",
    )

data_status_bar(node=sel_node)
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest && make features</code>.")
    st.stop()

node_df = features.filter(pl.col("node_id") == sel_node).sort("timestamp_utc")

# ── Regime distribution + transition matrix ───────────────────────────────────
section("Regime distribution and transition matrix (all nodes)")
d_left, d_right = st.columns([1, 2])

trans_norm = None  # will be computed below

with d_left:
    if "regime" in features.columns:
        counts = features["regime"].value_counts().sort("regime").to_pandas()
        counts["regime_name"] = counts["regime"].map(REGIME_NAMES)
        counts["pct"] = counts["count"] / counts["count"].sum() * 100

        fig_bar = go.Figure(go.Bar(
            x=counts["pct"],
            y=counts["regime_name"],
            orientation="h",
            marker_color=[REGIME_COLORS.get(int(r), C_GRAY) for r in counts["regime"]],
            text=[f"{p:.2f}%" for p in counts["pct"]],
            textposition="outside",
            textfont=dict(size=9, color="#8892a4"),
            hovertemplate="%{y}: %{x:.2f}% of intervals<extra></extra>",
        ))
        fig_bar.update_layout(**chart_layout(
            height=310, title="Regime Frequency (% of all intervals, all nodes)",
            xaxis=dict(title=dict(text="% of intervals", font=dict(size=10))),
            yaxis=dict(autorange="reversed"),
            showlegend=False,
        ))
        st.plotly_chart(fig_bar, use_container_width=True)

with d_right:
    if "regime" in node_df.columns:
        rv = node_df["regime"].to_list()
        n_r = 7
        trans = np.zeros((n_r, n_r))
        for i in range(len(rv) - 1):
            a, b = int(rv[i]), int(rv[i + 1])
            if 0 <= a < n_r and 0 <= b < n_r:
                trans[a][b] += 1
        row_sums = trans.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        trans_norm = trans / row_sums

        labels = [f"{k}·{v[:9]}" for k, v in REGIME_NAMES.items()]
        fig_trans = go.Figure(go.Heatmap(
            z=trans_norm, x=labels, y=labels,
            colorscale=[
                [0.0, "#0a0e1a"], [0.2, "#131e35"],
                [0.5, rgba(C_CYAN, 0.4)], [1.0, C_CYAN],
            ],
            text=np.round(trans_norm, 2),
            texttemplate="%{text}",
            textfont=dict(size=8),
            hovertemplate="From: %{y}<br>To: %{x}<br>Prob: %{z:.3f}<extra></extra>",
        ))
        fig_trans.update_layout(**chart_layout(
            height=360, title=f"Transition Matrix · {sel_node}",
            xaxis=dict(side="bottom", tickfont=dict(size=8)),
            yaxis=dict(autorange="reversed", tickfont=dict(size=8)),
        ))
        st.plotly_chart(fig_trans, use_container_width=True)

st.divider()

# ── Regime persistence table ──────────────────────────────────────────────────
section("Regime Persistence")

if "regime" in node_df.columns and trans_norm is not None:
    rv = node_df["regime"].to_list()
    persistence: dict[int, list[int]] = {i: [] for i in range(7)}
    curr, run = rv[0], 1
    for r in rv[1:]:
        if int(r) == int(curr):
            run += 1
        else:
            persistence[int(curr)].append(run)
            curr, run = r, 1
    persistence[int(curr)].append(run)

    import pandas as pd
    rows = []
    for rid, runs in persistence.items():
        if not runs:
            continue
        rows.append({
            "Regime": f"{rid} · {REGIME_NAMES[rid]}",
            "Episodes": len(runs),
            "Avg Duration (intervals)": f"{np.mean(runs):.1f}",
            "Max Duration (intervals)": int(np.max(runs)),
            "P(self-loop)": f"{trans_norm[rid][rid]:.3f}",
        })

    persist_df = pd.DataFrame(rows)
    if not persist_df.empty:
        st.dataframe(persist_df.set_index("Regime"), use_container_width=True, height=270)

st.divider()

# ── Regime timeline ───────────────────────────────────────────────────────────
section(f"Regime timeline: {sel_node}")

node_tail = node_df.tail(lookback)
if "regime" in node_tail.columns:
    tv   = node_tail["regime"].to_list()
    ts   = node_tail["timestamp_utc"].to_list()
    ex_v = node_tail["flexibility_exhaustion_score"].to_list() if "flexibility_exhaustion_score" in node_tail.columns else []

    fig_tl = go.Figure()
    fig_tl.add_trace(go.Scatter(
        x=ts, y=tv, mode="markers",
        marker=dict(color=[REGIME_COLORS.get(int(r), C_GRAY) for r in tv], size=4, symbol="square"),
        text=[REGIME_NAMES.get(int(r), str(r)) for r in tv],
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Regime: %{text}<extra></extra>",
        name="Regime",
    ))
    add_exhaustion_bands(fig_tl, ts, ex_v)
    fig_tl.update_layout(**chart_layout(
        height=210, title="Regime Over Time (shaded = exhaustion)",
        yaxis=dict(
            tickvals=list(REGIME_NAMES.keys()),
            ticktext=[f"{k}·{v[:12]}" for k, v in REGIME_NAMES.items()],
            gridcolor="#1a2540", tickfont=dict(size=8),
        ),
    ))
    st.plotly_chart(fig_tl, use_container_width=True)

st.divider()

# ── Feature profiles by regime ────────────────────────────────────────────────
section("Mean Feature Values by Regime")

score_cols = [c for c in [
    "opportunity_score", "flexibility_exhaustion_score", "executable_flexibility_score",
    "battery_synchronization_pressure", "recharge_scarcity_score",
    "renewable_oversupply_score", "congestion_persistence_24h",
] if c in features.columns]

if score_cols and "regime" in features.columns:
    profiles = (
        features.select(["regime"] + score_cols)
        .group_by("regime")
        .agg([pl.col(c).mean().alias(c) for c in score_cols])
        .sort("regime")
        .to_pandas()
    )
    profiles["regime_name"] = profiles["regime"].map(REGIME_NAMES)
    short_vars = {
        c: c.replace("_score", "").replace("_24h", "").replace("_", " ") for c in score_cols
    }
    import pandas as pd
    melted = profiles.melt(id_vars=["regime", "regime_name"], value_vars=score_cols)
    melted["var_label"] = melted["variable"].map(short_vars)
    color_map = {name: REGIME_COLORS.get(int(rid), C_GRAY)
                 for rid, name in zip(profiles["regime"], profiles["regime_name"])}
    fig_prof = px.bar(
        melted, x="var_label", y="value", color="regime_name",
        barmode="group", color_discrete_map=color_map, height=340,
    )
    fig_prof.update_layout(**chart_layout(height=340, title="Mean Score by Regime (composite proxy signals)"))
    fig_prof.update_layout(xaxis_title="", yaxis_title="Mean Value (unitless score)")
    st.plotly_chart(fig_prof, use_container_width=True)

# ── HMM ───────────────────────────────────────────────────────────────────────
hmm_path = settings.model_dir / "hmm_regime.pkl"
if hmm_path.exists():
    st.divider()
    section("HMM Latent States")
    try:
        import pickle
        from app.models.hmm_regime_model import HMM_FEATURES, SCALER_PATH, get_transition_matrix

        with open(hmm_path, "rb") as f:
            hmm = pickle.load(f)
        with open(SCALER_PATH, "rb") as f:
            scaler = pickle.load(f)

        feat_cols = [c for c in HMM_FEATURES if c in features.columns]
        X = features.select(feat_cols).to_pandas().values.astype(float)
        X = np.nan_to_num(X, nan=0.0)
        states = hmm.predict(scaler.transform(X))
        features_hmm = features.with_columns(pl.Series("hmm_state", states))

        h1, h2 = st.columns(2)
        with h1:
            tm = get_transition_matrix(hmm)
            fig_ht = go.Figure(go.Heatmap(
                z=tm,
                colorscale=[[0, "#0a0e1a"], [1.0, "#9c6cf2"]],
                text=np.round(tm, 3), texttemplate="%{text}", textfont=dict(size=9),
            ))
            fig_ht.update_layout(**chart_layout(height=280, title="HMM Transition Matrix"))
            st.plotly_chart(fig_ht, use_container_width=True)
        with h2:
            hc = features_hmm["hmm_state"].value_counts().sort("hmm_state").to_pandas()
            fig_hb = go.Figure(go.Bar(
                x=hc["hmm_state"].astype(str), y=hc["count"],
                marker_color=C_CYAN,
                hovertemplate="State %{x}: %{y:,} intervals<extra></extra>",
            ))
            fig_hb.update_layout(**chart_layout(height=280, title="HMM State Distribution"))
            st.plotly_chart(fig_hb, use_container_width=True)
    except Exception as e:
        info_card(f"HMM loaded but prediction failed: {e}")
else:
    info_card("HMM not trained. Run <code>make train</code>. Note: HMM latent states do not map cleanly to the rule-based regime labels.")
