"""Page 3: Node Deep Dive."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import polars as pl
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Node Deep Dive · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, data_status_bar, synthetic_warning,
    chart_layout, rgba,
    C_RED, C_ORANGE, C_GREEN, C_CYAN, C_BLUE, C_PURPLE, C_GRAY, C_YELLOW,
    REGIME_COLORS, add_exhaustion_bands, add_negative_price_markers,
)
from dashboard.data_status import get_status
apply()

from app.utils.config import settings
from app.features.regime_features import REGIME_NAMES


@st.cache_data(ttl=300)
def load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


@st.cache_data(ttl=300)
def load_predictions() -> pl.DataFrame:
    p = settings.parquet_dir / "predictions" / "latest.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


page_header("Node Deep Dive", "Price, congestion, synchronization pressure, and regime for one node")

features = load_features()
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

# ── Status bar ────────────────────────────────────────────────────────────────
status = get_status()
data_status_bar(node=sel_node)
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest && make features</code>.")
    st.stop()

nd = features.filter(pl.col("node_id") == sel_node).sort("timestamp_utc").tail(lookback)
ts = nd["timestamp_utc"].to_list()

# ── Latest signal card ────────────────────────────────────────────────────────
if len(nd) > 0:
    r    = nd.tail(1).to_dicts()[0]
    reg  = int(r.get("regime", 0) or 0)
    exh  = r.get("flexibility_exhaustion_score", 0) or 0
    ef   = r.get("executable_flexibility_score", 0) or 0
    sync = r.get("battery_synchronization_pressure", 0) or 0

    # Generate one-sentence summary
    if reg == 4:
        summary = f"Regime 4: <strong>Flexibility Exhaustion</strong>. Exhaustion score {exh:.2f}, exec flex {ef:.2f}. Synchronization pressure likely compressing spread capture."
    elif reg == 2:
        summary = f"Regime 2: <strong>Synchronized Charging</strong>. Charge pressure elevated, renewable oversupply high. Battery fleet likely charging into the same window."
    elif reg == 1:
        summary = f"Regime 1: <strong>Opportunity Emerging</strong>. Spread visible, executability positive, exhaustion below threshold."
    elif reg == 5:
        summary = f"Regime 5: <strong>Decayed Arbitrage</strong>. Opportunity score elevated but executability non-positive."
    elif exh > 1.5:
        summary = f"Exhaustion score {exh:.2f} -- elevated but below regime threshold (2.0). Approaching stressed conditions."
    else:
        summary = f"Regime 0: Normal. No significant exhaustion or stress detected."

    section(f"Latest signal: {sel_node}")
    st.markdown(f'<div class="info-card">{summary}</div>', unsafe_allow_html=True)

    s1, s2, s3, s4, s5, s6, s7, s8 = st.columns(8)
    s1.metric("RT LMP",    f"${r.get('rt_lmp', 0):.2f}/MWh")
    s2.metric("DA LMP",    f"${r.get('da_lmp', 0):.2f}/MWh")
    s3.metric("Spread",    f"${r.get('da_rt_spread', 0):+.2f}/MWh")
    s4.metric("Congestion",f"${r.get('congestion_component', 0):+.2f}/MWh")
    s5.metric("Exhaustion",f"{exh:.2f}")
    s6.metric("Exec Flex", f"{ef:.2f}")
    s7.metric("Sync Press",f"{sync:.2f}")
    s8.metric("Regime",    f"{reg}·{REGIME_NAMES[reg][:8]}")

st.divider()

# Helper: exhaustion bands for all charts
_ex_ts  = ts
_ex_v   = nd["flexibility_exhaustion_score"].to_list() if "flexibility_exhaustion_score" in nd.columns else []

# ── Row 1: DA/RT LMP + Spread ─────────────────────────────────────────────────
section("Price & Spread")
r1l, r1r = st.columns(2)

with r1l:
    fig_lmp = go.Figure()
    if "rt_lmp" in nd.columns:
        lmp_v = nd["rt_lmp"].to_list()
        fig_lmp.add_trace(go.Scatter(
            x=ts, y=lmp_v, name="RT LMP",
            line=dict(color=C_RED, width=1.5),
            hovertemplate="RT LMP: $%{y:.2f}/MWh<extra></extra>",
        ))
        # Negative price markers
        add_negative_price_markers(fig_lmp, ts, lmp_v)
    if "da_lmp" in nd.columns:
        fig_lmp.add_trace(go.Scatter(
            x=ts, y=nd["da_lmp"].to_list(), name="DA LMP",
            line=dict(color=C_BLUE, width=1.5, dash="dash"),
            hovertemplate="DA LMP: $%{y:.2f}/MWh<extra></extra>",
        ))
    add_exhaustion_bands(fig_lmp, _ex_ts, _ex_v)
    fig_lmp.update_layout(**chart_layout(height=255, title="DA & RT LMP ($/MWh)"))
    st.plotly_chart(fig_lmp, use_container_width=True)

with r1r:
    fig_spread = go.Figure()
    if "da_rt_spread" in nd.columns:
        sv = nd["da_rt_spread"].to_list()
        fig_spread.add_trace(go.Bar(
            x=ts, y=sv,
            marker_color=[C_GREEN if v > 0 else C_RED for v in sv],
            name="DA-RT Spread",
            hovertemplate="Spread: $%{y:+.2f}/MWh<extra></extra>",
        ))
    if "spread_visibility" in nd.columns:
        fig_spread.add_trace(go.Scatter(
            x=ts, y=nd["spread_visibility"].to_list(),
            name="Visibility Z", yaxis="y2",
            line=dict(color=C_YELLOW, width=1),
            hovertemplate="Visibility Z: %{y:.2f}<extra></extra>",
        ))
        fig_spread.update_layout(yaxis2=dict(
            overlaying="y", side="right", gridcolor="#1a2540",
            tickfont=dict(size=9, color="#6b7a99"), zerolinecolor="#1a2540",
            title=dict(text="Z", font=dict(size=9)),
        ))
    add_exhaustion_bands(fig_spread, _ex_ts, _ex_v)
    fig_spread.update_layout(**chart_layout(height=255, title="DA/RT Spread & Visibility ($/MWh)"))
    st.plotly_chart(fig_spread, use_container_width=True)

# ── Row 2: Congestion + Battery Pressure ──────────────────────────────────────
section("Congestion & Battery Synchronization (inferred proxy)")
r2l, r2r = st.columns(2)

with r2l:
    fig_cong = go.Figure()
    if "congestion_component" in nd.columns:
        fig_cong.add_trace(go.Scatter(
            x=ts, y=nd["congestion_component"].to_list(),
            name="Congestion", fill="tozeroy",
            fillcolor=rgba(C_PURPLE, 0.18), line=dict(color=C_PURPLE, width=1.5),
            hovertemplate="Congestion: $%{y:+.2f}/MWh<extra></extra>",
        ))
    if "congestion_persistence_24h" in nd.columns:
        fig_cong.add_trace(go.Scatter(
            x=ts, y=nd["congestion_persistence_24h"].to_list(),
            name="Persistence (24h)", yaxis="y2",
            line=dict(color=C_ORANGE, width=1, dash="dot"),
            hovertemplate="Persistence: %{y:.2%}<extra></extra>",
        ))
        fig_cong.update_layout(yaxis2=dict(
            overlaying="y", side="right", gridcolor="#1a2540",
            tickfont=dict(size=9, color="#6b7a99"), zerolinecolor="#1a2540",
            title=dict(text="%", font=dict(size=9)),
        ))
    add_exhaustion_bands(fig_cong, _ex_ts, _ex_v)
    fig_cong.update_layout(**chart_layout(height=255, title="Congestion Component ($/MWh) & Persistence"))
    st.plotly_chart(fig_cong, use_container_width=True)

with r2r:
    fig_sync = go.Figure()
    if "battery_charge_pressure" in nd.columns:
        fig_sync.add_trace(go.Scatter(
            x=ts, y=nd["battery_charge_pressure"].to_list(),
            name="Charge Pressure", fill="tozeroy",
            fillcolor=rgba(C_CYAN, 0.15), line=dict(color=C_CYAN, width=1.2),
            hovertemplate="Charge: %{y:.3f} (score)<extra></extra>",
        ))
    if "battery_discharge_pressure" in nd.columns:
        fig_sync.add_trace(go.Scatter(
            x=ts, y=nd["battery_discharge_pressure"].to_list(),
            name="Discharge Pressure", fill="tozeroy",
            fillcolor=rgba(C_RED, 0.15), line=dict(color=C_RED, width=1.2),
            hovertemplate="Discharge: %{y:.3f} (score)<extra></extra>",
        ))
    if "recharge_scarcity_score" in nd.columns:
        fig_sync.add_trace(go.Scatter(
            x=ts, y=nd["recharge_scarcity_score"].to_list(),
            name="Recharge Scarcity", line=dict(color=C_ORANGE, width=1.5, dash="dash"),
            hovertemplate="Scarcity: %{y:.3f} (score)<extra></extra>",
        ))
    fig_sync.update_layout(**chart_layout(height=255, title="Battery Pressure & Recharge Scarcity (inferred)"))
    st.plotly_chart(fig_sync, use_container_width=True)

# ── Row 3: Flexibility scores ─────────────────────────────────────────────────
section("Executable Flexibility & Exhaustion Score")
r3l, r3r = st.columns(2)

with r3l:
    fig_flex = go.Figure()
    if "executable_flexibility_score" in nd.columns:
        fig_flex.add_trace(go.Scatter(
            x=ts, y=nd["executable_flexibility_score"].to_list(),
            name="Executable Flex", fill="tozeroy",
            fillcolor=rgba(C_CYAN, 0.15), line=dict(color=C_CYAN, width=1.8),
            hovertemplate="Exec Flex: %{y:.3f} (score)<extra></extra>",
        ))
    if "flexibility_exhaustion_score" in nd.columns:
        fig_flex.add_trace(go.Scatter(
            x=ts, y=nd["flexibility_exhaustion_score"].to_list(),
            name="Exhaustion", line=dict(color=C_RED, width=1.8),
            hovertemplate="Exhaustion: %{y:.3f} (score)<extra></extra>",
        ))
    fig_flex.add_hline(y=0,   line_dash="dot", line_color=C_GRAY, line_width=0.7)
    fig_flex.add_hline(y=2.0, line_dash="dash", line_color=C_RED, line_width=0.9,
                       annotation_text="Exhaustion threshold (2.0)",
                       annotation_font=dict(size=8, color=C_RED))
    fig_flex.update_layout(**chart_layout(height=255, title="Flexibility Scores (composite proxy)"))
    st.plotly_chart(fig_flex, use_container_width=True)

with r3r:
    # Opportunity + executability
    fig_opp = go.Figure()
    if "opportunity_score" in nd.columns:
        fig_opp.add_trace(go.Scatter(
            x=ts, y=nd["opportunity_score"].to_list(),
            name="Opportunity", line=dict(color=C_GREEN, width=1.5),
            hovertemplate="Opportunity: %{y:.3f} (score)<extra></extra>",
        ))
    if "executability_score" in nd.columns:
        fig_opp.add_trace(go.Scatter(
            x=ts, y=nd["executability_score"].to_list(),
            name="Executability", line=dict(color=C_CYAN, width=1.5, dash="dash"),
            hovertemplate="Executability: %{y:.3f} (score)<extra></extra>",
        ))
    if "convexity_score" in nd.columns:
        fig_opp.add_trace(go.Scatter(
            x=ts, y=nd["convexity_score"].to_list(),
            name="Convexity", line=dict(color=C_PURPLE, width=1.2, dash="dot"),
            hovertemplate="Convexity: %{y:.3f} (score)<extra></extra>",
        ))
    fig_opp.add_hline(y=0, line_dash="dot", line_color=C_GRAY, line_width=0.7)
    fig_opp.update_layout(**chart_layout(height=255, title="Opportunity, Executability & Convexity Scores"))
    st.plotly_chart(fig_opp, use_container_width=True)

# ── Row 4: Regime timeline with coloured bands ────────────────────────────────
section("Regime Timeline")
if "regime" in nd.columns:
    rv    = nd["regime"].to_list()
    r_col = [REGIME_COLORS.get(int(r), C_GRAY) for r in rv]
    r_nm  = [REGIME_NAMES.get(int(r), str(r)) for r in rv]

    fig_reg = go.Figure()
    fig_reg.add_trace(go.Scatter(
        x=ts, y=rv, mode="markers",
        marker=dict(color=r_col, size=5, symbol="square"),
        text=r_nm,
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Regime: %{text}<extra></extra>",
        name="Regime",
    ))
    add_exhaustion_bands(fig_reg, ts, _ex_v)
    fig_reg.update_layout(**chart_layout(
        height=200, title="Regime Timeline (rule-based classifier)",
        yaxis=dict(
            tickvals=list(REGIME_NAMES.keys()),
            ticktext=[f"{k}·{v[:12]}" for k, v in REGIME_NAMES.items()],
            gridcolor="#1a2540", tickfont=dict(size=8),
        ),
    ))
    st.plotly_chart(fig_reg, use_container_width=True)

# ── Model predictions (if available) ─────────────────────────────────────────
preds = load_predictions()
if not preds.is_empty():
    section("LightGBM model probabilities")
    node_preds = preds.filter(pl.col("node_id") == sel_node).sort("timestamp_utc").tail(lookback)
    if not node_preds.is_empty():
        fig_p = go.Figure()
        for col, color, name in [
            ("prob_spread_decay_1h",    C_ORANGE, "P(Spread Decay 1h)"),
            ("prob_spread_reversal_1h", C_RED,    "P(Spread Reversal 1h)"),
            ("prob_non_executable",     C_PURPLE,  "P(Non-executable)"),
        ]:
            if col in node_preds.columns:
                fig_p.add_trace(go.Scatter(
                    x=node_preds["timestamp_utc"].to_list(),
                    y=node_preds[col].to_list(),
                    name=name, line=dict(color=color, width=1.5),
                    hovertemplate=f"{name}: %{{y:.1%}}<extra></extra>",
                ))
        fig_p.add_hline(y=0.5, line_dash="dot", line_color=C_GRAY, line_width=0.8)
        fig_p.update_layout(**chart_layout(
            height=235, title="Model Probabilities (0–1)",
            yaxis=dict(range=[0, 1], tickformat=".0%"),
        ))
        st.plotly_chart(fig_p, use_container_width=True)
