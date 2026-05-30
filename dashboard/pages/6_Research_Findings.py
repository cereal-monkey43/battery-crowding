"""Page 6: Research Findings."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import json
import re
import polars as pl
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Research Findings · FlexTrap", layout="wide", page_icon="⚡")

from dashboard.theme import (
    apply, page_header, section, info_card, warn_card, data_status_bar, synthetic_warning,
    chart_layout, C_RED, C_ORANGE, C_GREEN, C_CYAN, C_GRAY, REGIME_COLORS,
)
from dashboard.data_status import get_status
apply()

from app.utils.config import settings

page_header("Research Findings", "Statistical tests and backtest results from real CAISO data")

# ── Load findings ─────────────────────────────────────────────────────────────
json_path    = settings.parquet_dir / "findings" / "latest.json"
parquet_path = settings.parquet_dir / "findings" / "latest.parquet"
findings, generated_at = [], ""

if json_path.exists():
    with open(json_path) as f:
        data = json.load(f)
    findings     = data.get("findings", [])
    generated_at = data.get("generated_at", "")
elif parquet_path.exists():
    findings = pl.read_parquet(parquet_path).to_dicts()

status = get_status()
data_status_bar()
if status.mode == "NO_DATA":
    warn_card("No real CAISO data. Run <code>make ingest && make research</code>.")
    st.stop()

if not findings:
    warn_card("No findings. Run <code>make research</code>.")
    st.stop()

# ── Category metadata ─────────────────────────────────────────────────────────
CATEGORY_META = {
    "flexibility_exhaustion": {
        "label": "Test 1: Exhaustion score vs. 1-hour spread decay",
        "color": C_RED,
        "finding_type": "Empirical",
        "badge": "OLS REGRESSION",
        "interp": "OLS with HC3 errors, hour-of-day and node fixed effects. Note: score is constructed from the same price data as spread, so circularity is present.",
    },
    "synchronization": {
        "label": "Test 2: Sync pressure vs. spread reversal",
        "color": C_ORANGE,
        "finding_type": "Empirical",
        "badge": "LOGIT REGRESSION",
        "interp": "Logit regression on binary spread-sign-flip outcome within 1 hour. Sync pressure is a market-condition proxy, not a direct measurement.",
    },
    "regime_comparison": {
        "label": "Test 4: Exhaustion vs. Opportunity regime distributions",
        "color": C_CYAN,
        "finding_type": "Empirical",
        "badge": "KS TEST",
        "interp": "KS test on spread decay distributions in Flexibility Exhaustion (regime 4) vs. Opportunity Emerging (regime 1) intervals.",
    },
    "strategy_comparison": {
        "label": "Backtest: Strategy C vs. B net revenue",
        "color": C_GREEN,
        "finding_type": "Backtest (real prices)",
        "badge": "BACKTEST",
        "interp": "Simplified simulator. No ancillary service revenue, no settlement lag, no multi-interval lookahead.",
    },
    "avoided_loss": {
        "label": "Backtest: Losses avoided by exhaustion filter",
        "color": C_GREEN,
        "finding_type": "Backtest (real prices)",
        "badge": "BACKTEST",
        "interp": "Losses avoided by Strategy D vs. Strategy A during Flexibility Exhaustion intervals. Magnitude depends on regime frequency in the sample.",
    },
    "capture_ratio": {
        "label": "Backtest: Average spread capture ratio",
        "color": C_CYAN,
        "finding_type": "Backtest (real prices)",
        "badge": "BACKTEST",
        "interp": "Fraction of available DA/RT spread actually captured per dispatch, by strategy.",
    },
    "regime_prevalence": {
        "label": "Descriptive: Regime frequency",
        "color": C_GRAY,
        "finding_type": "Descriptive",
        "badge": "DESCRIPTIVE",
        "interp": "Fraction of 5-minute intervals in each rule-based regime. Flexibility Exhaustion is rare; its impact is concentrated in a small number of high-cost events.",
    },
}

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("**Filter**")
    cats     = sorted({f.get("category", "other") for f in findings})
    sel_cats = st.multiselect(
        "Category", cats, default=cats,
        format_func=lambda c: CATEGORY_META.get(c, {}).get("label", c),
        label_visibility="collapsed",
    )
    sig_only = st.checkbox("Significant (p < 0.05) only", value=False)

filtered = [
    f for f in findings
    if f.get("category") in sel_cats
    and (not sig_only or (f.get("p_value") is not None and f.get("p_value") < 0.05))
]

# ── Summary strip ─────────────────────────────────────────────────────────────
n_sig = sum(1 for f in findings if f.get("p_value") is not None and f.get("p_value") < 0.05)
c1, c2, c3, c4 = st.columns([1, 1, 1, 3])
c1.metric("Findings", len(findings))
c2.metric("p < 0.05", n_sig)
c3.metric("Type", status.mode)
if generated_at:
    c4.markdown(
        f'<span style="font-size:0.7rem;color:#6b7a99;line-height:2.5;">Generated: {generated_at}</span>',
        unsafe_allow_html=True,
    )

st.divider()

# ── Statistical test findings ─────────────────────────────────────────────────
core_cats  = ["flexibility_exhaustion", "synchronization", "regime_comparison"]
core       = [f for f in filtered if f.get("category") in core_cats]
if core:
    section("Statistical tests (pre-specified hypotheses)")
    for f in core:
        cat   = f.get("category", "other")
        meta  = CATEGORY_META.get(cat, {})
        color = meta.get("color", C_GRAY)
        pval  = f.get("p_value")
        metric= f.get("metric")
        sig   = pval is not None and pval < 0.05
        ftype = meta.get("finding_type", "Unknown")

        with st.expander(
            f"▸ {meta.get('label', cat)}",
            expanded=True,
        ):
            # Type badge row
            ft_color = C_ORANGE if "Simulated" in ftype else (C_GREEN if ftype == "Empirical" else C_GRAY)
            st.markdown(
                f'<span class="badge" style="background:rgba(0,0,0,0.3);color:{ft_color};'
                f'border:1px solid {ft_color};">{ftype.upper()}</span>&nbsp;'
                f'<span class="badge" style="background:rgba(0,0,0,0.3);color:{color};'
                f'border:1px solid {color};">{meta.get("badge","")}</span>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div style="font-size:0.86rem;color:#e8eaf0;margin:0.4rem 0;">{f.get("finding","")}</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            if metric is not None:
                m1.metric("Statistic", f"{metric:.3f}" if abs(metric) < 100 else f"{metric:,.1f}")
            if pval is not None:
                pval_str = f"{pval:.2e}" if pval < 0.001 else f"{pval:.4f}"
                m2.metric("p-value", pval_str)
                m3.metric("Significant", "Yes" if sig else "No")
            m4.markdown(
                f'<div style="font-size:0.7rem;color:#6b7a99;margin-top:1.5rem;">{meta.get("interp","")}</div>',
                unsafe_allow_html=True,
            )

    st.divider()

# ── Backtest findings as compact cards ────────────────────────────────────────
back_cats = ["strategy_comparison", "avoided_loss", "capture_ratio"]
back      = [f for f in filtered if f.get("category") in back_cats]
if back:
    section("Backtest findings (simplified simulator, real prices)")
    cols = st.columns(min(len(back), 3))
    for i, f in enumerate(back):
        cat    = f.get("category", "other")
        meta   = CATEGORY_META.get(cat, {})
        color  = meta.get("color", C_GRAY)
        metric = f.get("metric")
        text   = f.get("finding", "")[:180]

        if cat == "capture_ratio" and metric is not None and abs(metric) < 2:
            metric_str = f"{metric:.1%}"
        elif metric is not None and abs(metric) > 100:
            metric_str = f"${metric:,.0f}" if "revenue" in (f.get("finding") or "").lower() or "loss" in (f.get("finding") or "").lower() else f"{metric:,.0f}"
        elif metric is not None:
            metric_str = f"{metric:.3f}"
        else:
            metric_str = "—"

        with cols[i % 3]:
            st.markdown(
                f"""
                <div style="background:#0f1629;border:1px solid #1a2540;border-left:3px solid {color};
                            border-radius:5px;padding:0.65rem 0.85rem;margin-bottom:0.55rem;">
                  <div style="font-size:0.6rem;text-transform:uppercase;letter-spacing:0.07em;
                              color:{color};font-weight:700;">{meta.get('badge','')} · {meta.get('finding_type','')}</div>
                  <div style="font-size:0.78rem;color:#e8eaf0;margin:0.3rem 0;">{text}{'…' if len(f.get('finding',''))>180 else ''}</div>
                  <div style="font-size:1.0rem;font-weight:700;color:{color};">{metric_str}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

# ── Regime prevalence bar ─────────────────────────────────────────────────────
prev = [f for f in filtered if f.get("category") == "regime_prevalence"]
if prev:
    section("Regime prevalence (% of intervals, all nodes)")
    from app.features.regime_features import REGIME_NAMES
    labels, values, colors = [], [], []
    for f in prev:
        text  = f.get("finding", "")
        pct   = f.get("metric", 0) or 0
        m     = re.search(r"Regime (\d+)", text)
        rid   = int(m.group(1)) if m else -1
        labels.append(f"{rid}·{REGIME_NAMES.get(rid, str(rid))[:14]}")
        values.append(max(pct, 0.001))
        colors.append(REGIME_COLORS.get(rid, C_GRAY))

    fig_prev = go.Figure(go.Bar(
        x=labels, y=values, marker_color=colors,
        text=[f"{v:.3f}%" for v in values],
        textposition="outside", textfont=dict(size=9),
        hovertemplate="%{x}: %{y:.3f}% of intervals<extra></extra>",
    ))
    fig_prev.update_layout(**chart_layout(
        height=265, title="Regime Prevalence (% of all 5-min intervals, all nodes)",
        xaxis=dict(tickangle=-20, tickfont=dict(size=8)), showlegend=False,
    ))
    st.plotly_chart(fig_prev, use_container_width=True)

st.divider()

# ── Caveats ───────────────────────────────────────────────────────────────────
section("Limitations")
info_card(
    "<strong>Battery dispatch intent is not observable.</strong> CAISO does not publish individual "
    "battery SOC or private bid data. Synchronization pressure is a market-condition proxy derived "
    "from aggregate fuel mix and LMP component signals. It captures conditions where synchronization "
    "tends to occur, not whether it actually did. If battery operators stagger their bids or use "
    "private demand response contracts, the proxy overestimates synchronization."
)
info_card(
    "<strong>Exhaustion score circularity.</strong> The exhaustion score is constructed from price "
    "and generation data. The spread outcome is also derived from price data. There is a positive "
    "mechanical correlation between score and outcome by construction. The regression coefficient "
    "shows that the score tracks spread decay. Whether it causes spread decay is a separate question."
)
info_card(
    "<strong>Backtest simplifications.</strong> No ancillary service opportunity cost. No CAISO "
    "settlement lag. No self-scheduling vs. bidding distinction. No multi-interval lookahead. "
    "The results show which filtering rule would have done better in simulation, not what a real "
    "operator would earn."
)
info_card(
    f"<strong>Data scope.</strong> Source: {status.source_label}. "
    f"Date range: {status.date_min or '?'} to {status.date_max or '?'}. "
    f"Nodes: {status.node_count} trading hubs and load aggregation points. "
    "Flexibility Exhaustion is a rare regime. Statistical tests on rare events are sensitive "
    "to which specific intervals happen to fall in the sample. Extending the historical window "
    "would improve confidence."
)
