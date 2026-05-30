"""Page 2: Flexibility Exhaustion."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import polars as pl
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Flexibility Exhaustion · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, warn_card, data_status_bar, synthetic_warning,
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


page_header(
    "Flexibility Exhaustion",
    "Exhaustion score and synchronization pressure across nodes",
)

features = load_features()
status   = get_status()
if features.is_empty():
    warn_card("No feature data. Run <code>make ingest && make features</code>.")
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

# ── Status bar ────────────────────────────────────────────────────────────────
data_status_bar(node=sel_node)
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest && make features</code>.")
    st.stop()

# ── Concept card ──────────────────────────────────────────────────────────────
info_card(
    "When exhaustion score &gt; 2.0 and executable flexibility &lt; 0 simultaneously, "
    "the system is classified as Flexibility Exhaustion. Installed capacity is online but "
    "synchronized battery dispatch has likely already compressed or reversed the visible spread. "
    "The synchronization signal is a proxy derived from market conditions, not a direct measurement."
)

st.divider()

# ── Leaderboard ───────────────────────────────────────────────────────────────
latest_ts = features["timestamp_utc"].max()
latest    = features.filter(pl.col("timestamp_utc") == latest_ts)

section("Latest interval, all nodes")
lb1, lb2 = st.columns(2)

_ex_cols  = ["node_id", "flexibility_exhaustion_score", "battery_synchronization_pressure",
             "recharge_scarcity_score", "congestion_persistence_24h", "regime"]
_ef_cols  = ["node_id", "executable_flexibility_score", "opportunity_score",
             "low_price_availability", "solar_recharge_window", "regime"]

with lb1:
    st.markdown(
        '<span style="font-size:0.72rem;color:#ff4560;font-weight:700;letter-spacing:0.05em;">'
        '▲ EXHAUSTION SCORE (high = risk)</span>', unsafe_allow_html=True,
    )
    cols = [c for c in _ex_cols if c in latest.columns]
    if cols:
        df_pd = latest.sort("flexibility_exhaustion_score", descending=True).select(cols).to_pandas()
        if "regime" in df_pd.columns:
            df_pd["regime"] = df_pd["regime"].map(lambda r: f"{r}·{REGIME_NAMES.get(int(r),'')[:8]}")
        st.dataframe(df_pd.set_index("node_id").round(3), use_container_width=True, height=215)

with lb2:
    st.markdown(
        '<span style="font-size:0.72rem;color:#00d4ff;font-weight:700;letter-spacing:0.05em;">'
        '▼ EXECUTABLE FLEXIBILITY (low = risk)</span>', unsafe_allow_html=True,
    )
    cols2 = [c for c in _ef_cols if c in latest.columns]
    if cols2:
        df_pd2 = latest.sort("executable_flexibility_score", descending=False).select(cols2).to_pandas()
        if "regime" in df_pd2.columns:
            df_pd2["regime"] = df_pd2["regime"].map(lambda r: f"{r}·{REGIME_NAMES.get(int(r),'')[:8]}")
        st.dataframe(df_pd2.set_index("node_id").round(3), use_container_width=True, height=215)

st.divider()

# ── Time series — all nodes ───────────────────────────────────────────────────
section("Exhaustion and executability scores, all nodes")
ts_sample = features.sort("timestamp_utc").tail(lookback * len(nodes))

ts1, ts2 = st.columns(2)

with ts1:
    if "flexibility_exhaustion_score" in features.columns:
        fig = go.Figure()
        for node in nodes:
            nd = ts_sample.filter(pl.col("node_id") == node).sort("timestamp_utc")
            fig.add_trace(go.Scatter(
                x=nd["timestamp_utc"].to_list(),
                y=nd["flexibility_exhaustion_score"].to_list(),
                name=node.split("-")[0], mode="lines", line=dict(width=1.3),
                hovertemplate=f"{node}: %{{y:.2f}}<extra></extra>",
            ))
        fig.add_hline(y=2.0, line_dash="dash", line_color=C_RED,
                      annotation_text="Exhaustion threshold (2.0)",
                      annotation_font=dict(size=8, color=C_RED))
        fig.update_layout(**chart_layout(height=300, title="Flexibility Exhaustion Score"))
        st.plotly_chart(fig, use_container_width=True)

with ts2:
    if "executable_flexibility_score" in features.columns:
        fig2 = go.Figure()
        for node in nodes:
            nd = ts_sample.filter(pl.col("node_id") == node).sort("timestamp_utc")
            fig2.add_trace(go.Scatter(
                x=nd["timestamp_utc"].to_list(),
                y=nd["executable_flexibility_score"].to_list(),
                name=node.split("-")[0], mode="lines", line=dict(width=1.3),
                hovertemplate=f"{node}: %{{y:.2f}}<extra></extra>",
            ))
        fig2.add_hline(y=0.0, line_dash="dash", line_color=C_ORANGE,
                       annotation_text="Executability boundary (0)",
                       annotation_font=dict(size=8, color=C_ORANGE))
        fig2.update_layout(**chart_layout(height=300, title="Executable Flexibility Score"))
        st.plotly_chart(fig2, use_container_width=True)

st.divider()

# ── Per-node: sync pressure + recharge scarcity ───────────────────────────────
section(f"Synchronization pressure and recharge scarcity (inferred proxy) -- {sel_node}")
nd2 = features.filter(pl.col("node_id") == sel_node).sort("timestamp_utc").tail(lookback)
ts  = nd2["timestamp_utc"].to_list()

p1, p2 = st.columns(2)

with p1:
    if all(c in nd2.columns for c in ["battery_charge_pressure", "battery_discharge_pressure"]):
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=ts, y=nd2["battery_charge_pressure"].to_list(),
            name="Charge Pressure", fill="tozeroy",
            fillcolor=rgba(C_CYAN, 0.20), line=dict(color=C_CYAN, width=1.5),
            hovertemplate="Charge pressure: %{y:.3f} (unitless score)<extra></extra>",
        ))
        fig3.add_trace(go.Scatter(
            x=ts, y=nd2["battery_discharge_pressure"].to_list(),
            name="Discharge Pressure", fill="tozeroy",
            fillcolor=rgba(C_RED, 0.20), line=dict(color=C_RED, width=1.5),
            hovertemplate="Discharge pressure: %{y:.3f} (unitless score)<extra></extra>",
        ))
        if "battery_synchronization_pressure" in nd2.columns:
            fig3.add_trace(go.Scatter(
                x=ts, y=nd2["battery_synchronization_pressure"].to_list(),
                name="Sync (total)", line=dict(color=C_ORANGE, width=2, dash="dot"),
                hovertemplate="Sync pressure: %{y:.3f}<extra></extra>",
            ))
        fig3.update_layout(**chart_layout(height=290, title="Battery Synchronization Pressure (inferred proxy)"))
        st.plotly_chart(fig3, use_container_width=True)

with p2:
    if "recharge_scarcity_score" in nd2.columns:
        rs_v = nd2["recharge_scarcity_score"].to_list()
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(
            x=ts, y=rs_v, fill="tozeroy",
            fillcolor=rgba(C_ORANGE, 0.20), line=dict(color=C_ORANGE, width=1.5),
            name="Recharge Scarcity",
            hovertemplate="Scarcity: %{y:.3f} (unitless score)<extra></extra>",
        ))
        fig4.update_layout(**chart_layout(height=290, title="Recharge Scarcity Score (proxy)"))
        st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ── Exhaustion vs Executability scatter ───────────────────────────────────────
section("Exhaustion vs. executability scatter (color = regime)")

if all(c in nd2.columns for c in ["flexibility_exhaustion_score", "executable_flexibility_score"]):
    ex_v  = nd2["flexibility_exhaustion_score"].to_list()
    ef_v  = nd2["executable_flexibility_score"].to_list()
    rv    = nd2["regime"].to_list() if "regime" in nd2.columns else [0] * len(ex_v)
    r_col = [REGIME_COLORS.get(int(r), C_GRAY) for r in rv]
    r_nm  = [REGIME_NAMES.get(int(r), str(r)) for r in rv]

    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=ef_v, y=ex_v, mode="markers",
        marker=dict(color=r_col, size=4, opacity=0.60),
        text=r_nm,
        hovertemplate=(
            "Exec Flex: %{x:.2f} (score)<br>"
            "Exhaustion: %{y:.2f} (score)<br>"
            "Regime: %{text}<extra></extra>"
        ),
        name="Observation",
    ))
    fig5.add_vline(x=0.0, line_dash="dot", line_color=C_ORANGE, line_width=0.9,
                   annotation_text="exec=0", annotation_font=dict(size=8, color=C_ORANGE))
    fig5.add_hline(y=2.0, line_dash="dot", line_color=C_RED, line_width=0.9,
                   annotation_text="exhaustion=2", annotation_font=dict(size=8, color=C_RED))

    # regime legend traces
    for rid, name in REGIME_NAMES.items():
        fig5.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers",
            marker=dict(color=REGIME_COLORS[rid], size=8),
            name=f"{rid}·{name}", showlegend=True,
        ))

    fig5.update_layout(**chart_layout(
        height=340, title=f"Exhaustion vs Executable Flexibility · {sel_node}",
        xaxis=dict(title=dict(text="Executable Flexibility Score", font=dict(size=10))),
        yaxis=dict(title=dict(text="Flexibility Exhaustion Score", font=dict(size=10))),
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=8)),
    ))
    st.plotly_chart(fig5, use_container_width=True)
