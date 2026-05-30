"""Page 1: Market Overview."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import polars as pl
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Market Overview · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, warn_card, data_status_bar, synthetic_warning,
    chart_layout, rgba,
    C_RED, C_ORANGE, C_GREEN, C_CYAN, C_BLUE, C_GRAY, C_YELLOW, C_PURPLE,
    REGIME_COLORS, add_exhaustion_bands,
)
from dashboard.data_status import get_status
apply()

from app.utils.config import settings
from app.features.regime_features import REGIME_NAMES

# Stacked-area fill colours (rgba so Plotly accepts them)
_MIX_FILLS = {
    "solar_mw":       (C_YELLOW, 0.70, "Solar"),
    "wind_mw":        (C_CYAN,   0.55, "Wind"),
    "hydro_mw":       (C_BLUE,   0.55, "Hydro"),
    "natural_gas_mw": (C_ORANGE, 0.55, "Gas"),
    "imports_mw":     (C_GRAY,   0.40, "Imports"),
}


@st.cache_data(ttl=300)
def load_fuelmix() -> pl.DataFrame:
    p = settings.parquet_dir / "fuelmix"
    if not p.exists():
        return pl.DataFrame()
    files = sorted(p.glob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]).sort("timestamp_utc") if files else pl.DataFrame()


@st.cache_data(ttl=300)
def load_features() -> pl.DataFrame:
    p = settings.parquet_dir / "node_features" / "latest.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


page_header("Market Overview", "Generation mix, ramp stress, and current regime")

fuelmix  = load_fuelmix()
features = load_features()
status   = get_status()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Node**")
    nodes    = sorted(features["node_id"].unique().to_list()) if not features.is_empty() else []
    sel_node = st.selectbox("Node", nodes, label_visibility="collapsed") if nodes else None
    st.markdown("**Lookback**")
    lookback = st.select_slider(
        "Lookback", options=[96, 288, 576, 1152, 2016], value=576,
        format_func=lambda x: {96: "8h", 288: "1d", 576: "2d", 1152: "4d", 2016: "7d"}[x],
        label_visibility="collapsed",
    )

# ── Status bar ────────────────────────────────────────────────────────────────
data_status_bar(node=sel_node or "")
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest</code> to pull data from GridStatus.")
    st.stop()

# ── KPI strip ─────────────────────────────────────────────────────────────────
section("Latest Interval")
k1, k2, k3, k4, k5, k6 = st.columns(6)

if not fuelmix.is_empty():
    lat = fuelmix.tail(1).to_dicts()[0]
    k1.metric("Solar",      f"{lat.get('solar_mw', 0):,.0f} MW")
    k2.metric("Wind",       f"{lat.get('wind_mw', 0):,.0f} MW")
    k3.metric("Battery",    f"{lat.get('net_battery_mw', 0):+,.0f} MW")
    k4.metric("Renewables", f"{lat.get('renewable_total_mw', 0):,.0f} MW")

if not features.is_empty() and sel_node:
    lat_f = (
        features.filter(pl.col("node_id") == sel_node)
        .sort("timestamp_utc").tail(1).to_dicts()
    )
    if lat_f:
        r = lat_f[0]
        k5.metric("Neg Price Freq (7d)", f"{(r.get('negative_price_frequency_7d') or 0):.1%}")
        reg = int(r.get("regime", 0) or 0)
        k6.metric("Dominant Regime", f"{reg} · {REGIME_NAMES[reg]}")

st.divider()

if fuelmix.is_empty() and features.is_empty():
    warn_card("No data. Run <code>make ingest && make features</code>.")
    st.stop()

# ── 2-column layout ───────────────────────────────────────────────────────────
left, right = st.columns([1, 1], gap="medium")

with left:
    # Generation mix stacked area
    section("Generation Mix")
    if not fuelmix.is_empty():
        fm  = fuelmix.tail(lookback * 12)
        ts  = fm["timestamp_utc"].to_list()
        fig = go.Figure()
        for col_key, (hex_c, alpha, label) in _MIX_FILLS.items():
            if col_key in fm.columns:
                fig.add_trace(go.Scatter(
                    x=ts, y=fm[col_key].to_list(),
                    name=label, stackgroup="one", mode="none",
                    fillcolor=rgba(hex_c, alpha),
                    line=dict(color=hex_c, width=0),
                    hovertemplate=f"{label}: %{{y:,.0f}} MW<extra></extra>",
                ))
        if "net_battery_mw" in fm.columns:
            fig.add_trace(go.Scatter(
                x=ts, y=fm["net_battery_mw"].to_list(),
                name="Battery (net)", mode="lines",
                line=dict(color=C_GREEN, width=1.5, dash="dot"),
                hovertemplate="Battery: %{y:+,.0f} MW<extra></extra>",
            ))
        fig.update_layout(**chart_layout(height=290, title="Generation Mix (MW)"))
        st.plotly_chart(fig, use_container_width=True)
    else:
        info_card("No fuel mix data.")

    # Net load ramp bar
    section("Net Load Ramp (1h)")
    if not features.is_empty() and sel_node and "net_load_ramp_1h" in features.columns:
        ramp_df  = features.filter(pl.col("node_id") == sel_node).sort("timestamp_utc").tail(lookback)
        ramp_ts  = ramp_df["timestamp_utc"].to_list()
        ramp_v   = ramp_df["net_load_ramp_1h"].to_list()
        ramp_col = [C_RED if v > 0 else C_CYAN for v in ramp_v]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            x=ramp_ts, y=ramp_v, marker_color=ramp_col,
            name="Ramp 1h",
            hovertemplate="Ramp: %{y:+,.0f} MW<extra></extra>",
        ))
        fig2.add_hline(y=0, line_color=C_GRAY, line_width=0.8)
        fig2.update_layout(**chart_layout(height=210, title="Net load ramp, 1h (MW)"))
        st.plotly_chart(fig2, use_container_width=True)

with right:
    if not features.is_empty() and sel_node:
        nd  = features.filter(pl.col("node_id") == sel_node).sort("timestamp_utc").tail(lookback)
        ts_n = nd["timestamp_utc"].to_list()

        # DA/RT Spread
        section("DA / RT Spread")
        if "da_rt_spread" in nd.columns:
            sv   = nd["da_rt_spread"].to_list()
            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=ts_n, y=sv,
                marker_color=[C_GREEN if v > 0 else C_RED for v in sv],
                name="DA-RT Spread",
                hovertemplate="Spread: $%{y:+.2f}/MWh<extra></extra>",
            ))
            if "spread_visibility" in nd.columns:
                fig3.add_trace(go.Scatter(
                    x=ts_n, y=nd["spread_visibility"].to_list(),
                    name="Visibility Z", yaxis="y2",
                    line=dict(color=C_YELLOW, width=1),
                    hovertemplate="Visibility Z: %{y:.2f}<extra></extra>",
                ))
                fig3.update_layout(yaxis2=dict(
                    overlaying="y", side="right", gridcolor="#1a2540",
                    tickfont=dict(size=9, color="#6b7a99"), zerolinecolor="#1a2540",
                    title=dict(text="Z", font=dict(size=9)),
                ))
            fig3.update_layout(**chart_layout(height=230, title=f"DA/RT Spread · {sel_node} ($/MWh)"))
            st.plotly_chart(fig3, use_container_width=True)

        # Congestion component
        section("Congestion Component")
        if "congestion_component" in nd.columns:
            cong_v = nd["congestion_component"].to_list()
            fig4   = go.Figure()
            fig4.add_trace(go.Scatter(
                x=ts_n, y=cong_v, fill="tozeroy",
                fillcolor=rgba(C_PURPLE, 0.18),
                line=dict(color=C_PURPLE, width=1.5),
                name="Congestion",
                hovertemplate="Congestion: $%{y:+.2f}/MWh<extra></extra>",
            ))
            fig4.update_layout(**chart_layout(height=195, title="Congestion Component ($/MWh)"))
            st.plotly_chart(fig4, use_container_width=True)

        # Regime timeline with colour bands
        section("Regime Timeline")
        if "regime" in nd.columns:
            rv     = nd["regime"].to_list()
            r_col  = [REGIME_COLORS.get(int(r), C_GRAY) for r in rv]
            r_name = [REGIME_NAMES.get(int(r), str(r)) for r in rv]

            fig5 = go.Figure()
            fig5.add_trace(go.Scatter(
                x=ts_n, y=rv, mode="markers",
                marker=dict(color=r_col, size=5, symbol="square"),
                text=r_name,
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Regime: %{text}<extra></extra>",
                name="Regime",
            ))
            # Highlight exhaustion
            if "flexibility_exhaustion_score" in nd.columns:
                add_exhaustion_bands(fig5, ts_n, nd["flexibility_exhaustion_score"].to_list())
            fig5.update_layout(**chart_layout(
                height=175, title="Regime Timeline",
                yaxis=dict(
                    tickvals=list(REGIME_NAMES.keys()),
                    ticktext=[f"{k}·{v[:10]}" for k, v in REGIME_NAMES.items()],
                    gridcolor="#1a2540", tickfont=dict(size=8),
                ),
            ))
            st.plotly_chart(fig5, use_container_width=True)
    else:
        info_card("Select a node in the sidebar to view spread, congestion, and regime data.")
