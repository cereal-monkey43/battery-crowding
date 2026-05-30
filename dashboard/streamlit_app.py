"""FlexTrap landing page."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import polars as pl
import streamlit as st

st.set_page_config(
    page_title="FlexTrap · CAISO Battery Microstructure",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.theme import apply, page_header, section, info_card, warn_card, data_status_bar, C_GREEN, C_RED
from dashboard.data_status import get_status
apply()

from app.utils.config import settings

with st.sidebar:
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.9rem;border-bottom:1px solid #1a2540;margin-bottom:0.6rem;">
          <span style="font-size:1.05rem;font-weight:700;color:#e8eaf0;">⚡ FlexTrap</span><br>
          <span style="font-size:0.67rem;color:#6b7a99;">CAISO · Battery-Market Microstructure</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

page_header("FlexTrap", "Measuring flexibility exhaustion in battery-heavy power markets")
data_status_bar()

status = get_status()

# ── Stats strip ───────────────────────────────────────────────────────────────
features_path = settings.parquet_dir / "node_features" / "latest.parquet"
findings_path = settings.parquet_dir / "findings"      / "latest.parquet"
backtest_path = settings.parquet_dir / "backtest"      / "latest.parquet"

rt_rows   = status.row_counts.get("rt_lmp", 0)
date_rng  = f"{status.date_min}→{status.date_max}" if status.date_min else "—"

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Nodes",     status.node_count or len(settings.node_list))
c2.metric("RT LMP Rows", f"{rt_rows:,}" if rt_rows else "—")
c3.metric("Date Range",  date_rng)
c4.metric("Findings",    len(pl.read_parquet(findings_path)) if findings_path.exists() else "—")
c5.metric("Storage",     status.db_mode)

st.divider()

left, right = st.columns([3, 2], gap="large")

with left:
    section("What this is")
    st.markdown(
        """
Installed battery capacity is a poor proxy for executable flexibility in markets with high
solar penetration. CAISO's grid-scale batteries synchronize around the same charge window
(solar peak, 10am-3pm) and the same discharge window (evening ramp, 4-9pm). When this
synchronization is severe, visible DA/RT spreads compress or reverse before batteries can
capture them.

This project measures that effect with a **Flexibility Exhaustion Score** built from
real-time market conditions: synchronization pressure, congestion persistence, net-load ramp
stress, recharge scarcity, and spread visibility. Five dispatch strategies are backtested on
real DA/RT prices. The core finding is that strategies which filter for exhaustion show
higher revenue per MWh at the cost of fewer dispatches. The magnitude of the improvement
depends on how often Flexibility Exhaustion regimes occur in the sample.
        """
    )
    info_card(
        "Battery synchronization is <strong>inferred from market conditions</strong>, not directly observed. "
        "CAISO does not publish individual battery SOC or bid data. The synchronization pressure signal "
        "is derived from aggregate fuel mix and LMP component data."
    )

with right:
    section("Where to Start")
    st.markdown(
        """
| Page | Key Question |
|------|-------------|
| **Market Overview** | What is grid state right now? |
| **Flexibility Exhaustion** | Where is flexibility least executable? |
| **Node Deep Dive** | Why is this node stressed? |
| **Regime Discovery** | What state is the market in? |
| **Battery Backtest** | Which strategy worked and why? |
| **Research Findings** | What is statistically supported? |
        """
    )

st.divider()

section("Pipeline Status")

steps = [
    ("Ingest",   settings.parquet_dir / "lmp" / "rtm", "make ingest"),
    ("Features", features_path,                          "make features"),
    ("Train",    settings.model_dir,                     "make train"),
    ("Backtest", backtest_path,                           "make backtest"),
    ("Research", findings_path,                           "make research"),
]

cols = st.columns(len(steps))
for col, (name, path, cmd) in zip(cols, steps):
    ok = path.exists() if hasattr(path, "exists") else False
    dot_color = C_GREEN if ok else "#2a3a5a"
    col.markdown(
        f"""
        <div style="background:#0f1629;border:1px solid #1a2540;border-radius:5px;padding:0.55rem 0.75rem;">
          <span style="color:{dot_color};">●</span>&nbsp;
          <span style="font-weight:600;font-size:0.82rem;color:#e8eaf0;">{name}</span><br>
          <span style="font-size:0.66rem;color:#6b7a99;">{'Ready' if ok else cmd}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

section("Data Lineage")

for ds in status.datasets:
    if not ds.exists:
        badge = '<span class="badge badge-derived">MISSING</span>'
    elif ds.source in ("gridstatus",):
        badge = '<span class="badge badge-live">GRIDSTATUS</span>'
    elif ds.source in ("caiso_oasis",):
        badge = '<span class="badge badge-historical">OASIS</span>'
    else:
        badge = '<span class="badge badge-derived">DERIVED</span>'

    rows_str   = f"{ds.rows:,}" if ds.rows > 0 else "—"
    date_str   = f"{ds.date_min or '—'} → {ds.date_max or '—'}"
    miss_str   = f"{ds.missingness_pct:.1f}% missing" if ds.exists else ""
    exists_icon  = "●" if ds.exists else "○"
    exists_color = C_GREEN if ds.exists else "#2a3a5a"
    st.markdown(
        f"""
        <div style="display:flex;gap:1rem;align-items:center;padding:0.3rem 0;
                    border-bottom:1px solid #1a2540;font-size:0.78rem;">
          <span style="color:{exists_color};width:0.8rem;">{exists_icon}</span>
          <span style="color:#e8eaf0;width:7rem;font-weight:500;">{ds.name}</span>
          {badge}
          <span style="color:#6b7a99;">{date_str}</span>
          <span style="color:#6b7a99;">{miss_str}</span>
          <span style="color:#6b7a99;margin-left:auto;">{rows_str} rows</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
