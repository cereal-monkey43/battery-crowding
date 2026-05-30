"""Page 5: Battery Backtest."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import polars as pl
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Battery Backtest · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, warn_card, data_status_bar, synthetic_warning,
    chart_layout, rgba,
    C_RED, C_ORANGE, C_GREEN, C_CYAN, C_BLUE, C_GRAY,
    REGIME_COLORS, STRATEGY_COLORS, STRATEGY_NAMES,
)
from dashboard.data_status import get_status
apply()

from app.utils.config import settings
from app.backtest.metrics import compute_metrics, compare_strategies
from app.features.regime_features import REGIME_NAMES

_STRATEGY_DESC = {
    "A": "Charge when RT LMP < 20th-pct; discharge when > 80th-pct. No market-state filter.",
    "B": "Dispatch only when opportunity_score ≥ 1.5. Avoids low-signal intervals.",
    "C": "B + requires executable_flexibility ≥ 0 AND exhaustion < 2. Avoids Decayed Arbitrage regime.",
    "D": "C + completely skips regimes 4 (Exhaustion) and 5 (Decayed Arbitrage). Most conservative.",
    "E": "Contrarian. Fades spreads during extreme exhaustion. Research only; rarely fires.",
}


@st.cache_data(ttl=300)
def load_backtest() -> pl.DataFrame:
    p = settings.parquet_dir / "backtest" / "latest.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


page_header("Battery Backtest", "Five dispatch strategies, simulated on real DA/RT prices")

bt_df  = load_backtest()
status = get_status()

if bt_df.is_empty():
    warn_card("No backtest results. Run <code>make backtest</code>.")
    st.stop()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Node**")
    nodes    = sorted(bt_df["node_id"].unique().to_list()) if "node_id" in bt_df.columns else []
    sel_node = st.selectbox("Node", nodes, label_visibility="collapsed") if nodes else None
    st.markdown("**Strategies**")
    all_strats   = sorted(bt_df["strategy"].unique().to_list()) if "strategy" in bt_df.columns else []
    sel_strats   = st.multiselect(
        "Strategies", all_strats,
        default=[s for s in ["A", "B", "C", "D"] if s in all_strats],
        format_func=lambda s: STRATEGY_NAMES.get(s, s),
        label_visibility="collapsed",
    )

# ── Status bar + disclaimer ───────────────────────────────────────────────────
data_status_bar(node=sel_node or "")
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest && make backtest</code>.")
    st.stop()

info_card(
    "Simplified simulator: 10 MW / 40 MWh, 86% round-trip efficiency, "
    "SOC bounded [10%, 90%], 1.5 cycles/day max, $5/MWh degradation, $1/MWh transaction cost. "
    "No ancillary service revenue, no settlement lag, no self-scheduling constraints, no multi-interval lookahead. "
    "Results show relative strategy improvement, not expected real-world returns."
)

# ── Node filter ───────────────────────────────────────────────────────────────
if sel_node and "node_id" in bt_df.columns:
    bt_df = bt_df.filter(pl.col("node_id") == sel_node)

strats_present = [s for s in sel_strats if s in (bt_df["strategy"].unique().to_list() if "strategy" in bt_df.columns else [])]

# ── Strategy summary table ────────────────────────────────────────────────────
section("Strategy performance summary")

strat_dfs  = {s: bt_df.filter(pl.col("strategy") == s) for s in strats_present}
comparison = compare_strategies(strat_dfs)

if not comparison.is_empty():
    import pandas as pd
    cdf = comparison.to_pandas()
    cdf["Strategy"] = cdf["strategy"].map(STRATEGY_NAMES)
    display_cols = [c for c in [
        "Strategy", "total_revenue", "net_revenue", "revenue_per_mwh",
        "hit_rate", "avg_capture_ratio", "false_positive_rate",
        "max_drawdown", "reversal_loss", "avoided_loss",
    ] if c in cdf.columns]
    rename = {
        "total_revenue":      "Total Rev ($)",
        "net_revenue":        "Net Rev ($)",
        "revenue_per_mwh":    "Rev/MWh ($)",
        "hit_rate":           "Hit Rate",
        "avg_capture_ratio":  "Capture Ratio",
        "false_positive_rate":"False Pos %",
        "max_drawdown":       "Max Drawdown ($)",
        "reversal_loss":      "Reversal Loss ($)",
        "avoided_loss":       "Avoided Loss ($)",
    }
    disp = cdf[display_cols].rename(columns=rename).set_index("Strategy")
    for col in ["Total Rev ($)", "Net Rev ($)", "Max Drawdown ($)", "Reversal Loss ($)", "Avoided Loss ($)"]:
        if col in disp:
            disp[col] = disp[col].map(lambda x: f"${x:,.0f}" if pd.notna(x) else "—")
    for col in ["Rev/MWh ($)"]:
        if col in disp:
            disp[col] = disp[col].map(lambda x: f"${x:.1f}" if pd.notna(x) else "—")
    for col in ["Hit Rate", "Capture Ratio", "False Pos %"]:
        if col in disp:
            disp[col] = disp[col].map(lambda x: f"{x:.1%}" if pd.notna(x) else "—")
    st.dataframe(disp, use_container_width=True, height=215)

# Strategy descriptions
with st.expander("Strategy definitions", expanded=False):
    for s in strats_present:
        st.markdown(f"**{STRATEGY_NAMES.get(s, s)}:** {_STRATEGY_DESC.get(s, '')}")

st.divider()

# ── Cumulative PnL ────────────────────────────────────────────────────────────
section("Cumulative net PnL (simulated dispatch on real DA/RT prices)")

fig_pnl = go.Figure()
for strat in strats_present:
    sdf = bt_df.filter(pl.col("strategy") == strat)
    if "timestamp_utc" in sdf.columns:
        sdf = sdf.sort("timestamp_utc")
    pnl = np.nan_to_num(sdf["net_pnl"].to_numpy().astype(float))
    cum = np.cumsum(pnl)
    ts  = sdf["timestamp_utc"].to_list() if "timestamp_utc" in sdf.columns else list(range(len(cum)))
    fig_pnl.add_trace(go.Scatter(
        x=ts, y=cum,
        name=STRATEGY_NAMES.get(strat, strat),
        line=dict(color=STRATEGY_COLORS.get(strat, C_GRAY), width=2),
        hovertemplate=f"{STRATEGY_NAMES.get(strat, strat)}: $%{{y:,.0f}}<extra></extra>",
    ))
fig_pnl.add_hline(y=0, line_color=C_GRAY, line_width=0.8)
fig_pnl.update_layout(**chart_layout(height=340, title="Cumulative Net PnL ($)"))
fig_pnl.update_layout(yaxis=dict(title=dict(text="Cumulative Net PnL ($)", font=dict(size=10))))
st.plotly_chart(fig_pnl, use_container_width=True)

# ── Hit rate + Capture ratio ──────────────────────────────────────────────────
section("Hit rate and spread capture ratio by strategy")
b1, b2 = st.columns(2)

if not comparison.is_empty():
    cdf2  = comparison.to_pandas()
    cdf2  = cdf2[cdf2["strategy"].isin(strats_present)]
    cdf2["label"] = cdf2["strategy"].map(lambda s: STRATEGY_NAMES.get(s, s))
    bar_colors = [STRATEGY_COLORS.get(s, C_GRAY) for s in cdf2["strategy"]]

    with b1:
        fig_hit = go.Figure(go.Bar(
            x=cdf2["label"], y=cdf2.get("hit_rate", []),
            marker_color=bar_colors,
            text=[f"{v:.1%}" for v in cdf2.get("hit_rate", [])],
            textposition="outside", textfont=dict(size=10),
            hovertemplate="%{x}: %{y:.1%}<extra></extra>",
        ))
        fig_hit.update_layout(**chart_layout(
            height=260, title="Hit Rate",
            yaxis=dict(tickformat=".0%", range=[0, 1.1]), showlegend=False,
        ))
        st.plotly_chart(fig_hit, use_container_width=True)

    with b2:
        fig_cap = go.Figure(go.Bar(
            x=cdf2["label"], y=cdf2.get("avg_capture_ratio", []),
            marker_color=bar_colors,
            text=[f"{v:.1%}" for v in cdf2.get("avg_capture_ratio", [])],
            textposition="outside", textfont=dict(size=10),
            hovertemplate="%{x}: %{y:.1%}<extra></extra>",
        ))
        fig_cap.update_layout(**chart_layout(
            height=260, title="Average Spread Capture Ratio",
            yaxis=dict(tickformat=".0%", range=[0, 1.1]), showlegend=False,
        ))
        st.plotly_chart(fig_cap, use_container_width=True)

st.divider()

# ── SOC timeline + PnL by regime ──────────────────────────────────────────────
s1, s2 = st.columns(2)

with s1:
    section("SOC timeline, Strategy C")
    c_df = bt_df.filter(pl.col("strategy") == "C") if "C" in strats_present else pl.DataFrame()
    if not c_df.is_empty() and "soc_after" in c_df.columns:
        ts_c = c_df["timestamp_utc"].to_list() if "timestamp_utc" in c_df.columns else list(range(len(c_df)))
        fig_soc = go.Figure()
        fig_soc.add_trace(go.Scatter(
            x=ts_c, y=c_df["soc_after"].to_list(),
            fill="tozeroy", fillcolor=rgba(C_GREEN, 0.15),
            line=dict(color=C_GREEN, width=1.5), name="SOC",
            hovertemplate="SOC: %{y:.1%}<extra></extra>",
        ))
        fig_soc.add_hline(y=0.10, line_dash="dot", line_color=C_RED, line_width=0.9,
                          annotation_text="Min 10%", annotation_font=dict(size=8, color=C_RED))
        fig_soc.add_hline(y=0.90, line_dash="dot", line_color=C_CYAN, line_width=0.9,
                          annotation_text="Max 90%", annotation_font=dict(size=8, color=C_CYAN))
        fig_soc.update_layout(**chart_layout(
            height=270, title="SOC, Strategy C",
            yaxis=dict(tickformat=".0%", range=[0, 1]),
        ))
        st.plotly_chart(fig_soc, use_container_width=True)

with s2:
    section("Net PnL by regime, Strategy C")
    if not c_df.is_empty() and "regime" in c_df.columns:
        rpnl = (
            c_df.group_by("regime").agg(pl.col("net_pnl").sum().alias("total_pnl"))
            .sort("regime").to_pandas()
        )
        rpnl["regime_name"] = rpnl["regime"].map(REGIME_NAMES)
        fig_rpnl = go.Figure(go.Bar(
            x=rpnl["regime_name"], y=rpnl["total_pnl"],
            marker_color=[REGIME_COLORS.get(int(r), C_GRAY) for r in rpnl["regime"]],
            text=[f"${v:,.0f}" for v in rpnl["total_pnl"]],
            textposition="outside", textfont=dict(size=9),
            hovertemplate="%{x}: $%{y:,.0f}<extra></extra>",
        ))
        fig_rpnl.add_hline(y=0, line_color=C_GRAY, line_width=0.8)
        fig_rpnl.update_layout(**chart_layout(
            height=270, title="Net PnL by Regime (Strategy C, $)",
            xaxis=dict(tickangle=-25, tickfont=dict(size=8)), showlegend=False,
        ))
        st.plotly_chart(fig_rpnl, use_container_width=True)

# ── Dispatch markers ──────────────────────────────────────────────────────────
st.divider()
section("Dispatch actions vs RT LMP, Strategy C (last 288 intervals)")

c_tail = bt_df.filter(pl.col("strategy") == "C").tail(288) if "C" in strats_present else pl.DataFrame()
if not c_tail.is_empty() and "rt_lmp" in c_tail.columns:
    ts_t  = c_tail["timestamp_utc"].to_list() if "timestamp_utc" in c_tail.columns else list(range(len(c_tail)))
    lmp_v = c_tail["rt_lmp"].to_list()
    acts  = c_tail["action"].to_list()

    fig_dis = go.Figure()
    fig_dis.add_trace(go.Scatter(
        x=ts_t, y=lmp_v, name="RT LMP",
        line=dict(color=C_GRAY, width=1), opacity=0.6,
        hovertemplate="RT LMP: $%{y:.2f}/MWh<extra></extra>",
    ))
    charge_pts = [(t, l) for t, l, a in zip(ts_t, lmp_v, acts) if a == "charge"]
    dis_pts    = [(t, l) for t, l, a in zip(ts_t, lmp_v, acts) if a == "discharge"]
    if charge_pts:
        fig_dis.add_trace(go.Scatter(
            x=[p[0] for p in charge_pts], y=[p[1] for p in charge_pts],
            mode="markers", name="Charge",
            marker=dict(symbol="triangle-down", size=10, color=C_CYAN),
            hovertemplate="Charge at $%{y:.2f}/MWh<extra></extra>",
        ))
    if dis_pts:
        fig_dis.add_trace(go.Scatter(
            x=[p[0] for p in dis_pts], y=[p[1] for p in dis_pts],
            mode="markers", name="Discharge",
            marker=dict(symbol="triangle-up", size=10, color=C_RED),
            hovertemplate="Discharge at $%{y:.2f}/MWh<extra></extra>",
        ))
    fig_dis.update_layout(**chart_layout(height=295, title="Dispatch vs RT LMP ($/MWh)"))
    st.plotly_chart(fig_dis, use_container_width=True)
