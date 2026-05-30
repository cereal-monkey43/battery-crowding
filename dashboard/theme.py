"""Shared dark-theme CSS, chart defaults, colour palette, and UI helpers."""
from __future__ import annotations
import streamlit as st


# ── rgba helper — fixes Plotly fillcolor bug (hex+suffix is invalid) ──────────

def rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Convert #RRGGBB hex to rgba(r,g,b,alpha) for Plotly fillcolor."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha:.2f})"


# ── Colour palette ────────────────────────────────────────────────────────────

C_RED    = "#ff4560"   # exhaustion / risk
C_ORANGE = "#ff8c42"   # warning / synthetic badge
C_GREEN  = "#00e396"   # opportunity / live badge
C_CYAN   = "#00d4ff"   # executable flexibility / historical badge
C_BLUE   = "#4a90e2"   # neutral-positive
C_PURPLE = "#9c6cf2"   # convexity
C_GRAY   = "#546e7a"   # normal / idle
C_YELLOW = "#ffb703"   # caution

REGIME_COLORS: dict[int, str] = {
    0: C_GRAY,
    1: C_GREEN,
    2: C_CYAN,
    3: C_ORANGE,
    4: C_RED,
    5: C_YELLOW,
    6: C_PURPLE,
}

STRATEGY_COLORS: dict[str, str] = {
    "A": C_GRAY,
    "B": C_BLUE,
    "C": C_GREEN,
    "D": C_CYAN,
    "E": C_PURPLE,
}

STRATEGY_NAMES: dict[str, str] = {
    "A": "A · Naive Arbitrage",
    "B": "B · Opportunity-Only",
    "C": "C · FlexTrap-Aware",
    "D": "D · Exhaustion-Avoidance",
    "E": "E · Contrarian",
}

# ── CSS ───────────────────────────────────────────────────────────────────────

_CSS = """
<style>
/* ── Base ──────────────────────────────────────────────────────────────────── */
[data-testid="stAppViewContainer"] { background: #0a0e1a; }
[data-testid="stHeader"]            { background: #0a0e1a; border-bottom: 1px solid #1a2540; }
[data-testid="stSidebar"]           { background: #0d1220; border-right: 1px solid #1a2540; }
section[data-testid="stSidebarContent"] > div:first-child { padding-top: 0.75rem; }

/* ── Hide Streamlit chrome ──────────────────────────────────────────────────── */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }

/* ── Metric cards ──────────────────────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: #0f1629;
    border: 1px solid #1a2540;
    border-radius: 5px;
    padding: 0.55rem 0.8rem 0.4rem;
}
[data-testid="stMetricLabel"] > div {
    font-size: 0.62rem; color: #6b7a99;
    text-transform: uppercase; letter-spacing: 0.07em; font-weight: 500;
}
[data-testid="stMetricValue"] > div {
    font-size: 1.2rem; font-weight: 700; color: #e8eaf0; line-height: 1.15;
}

/* ── Divider ────────────────────────────────────────────────────────────────── */
hr { border-color: #1a2540 !important; margin: 0.5rem 0; }

/* ── Expander ───────────────────────────────────────────────────────────────── */
[data-testid="stExpander"] { background: #0f1629; border: 1px solid #1a2540; border-radius: 5px; }
details summary p { color: #b0bcd4; font-size: 0.82rem; }

/* ── Dataframe ──────────────────────────────────────────────────────────────── */
.stDataFrame { border: 1px solid #1a2540; border-radius: 5px; overflow: hidden; }

/* ── Tabs ───────────────────────────────────────────────────────────────────── */
[data-baseweb="tab-list"] { background: #0d1220; }
[data-baseweb="tab"] { color: #6b7a99; padding: 0.4rem 0.9rem; font-size: 0.78rem; }
[aria-selected="true"] { color: #00d4ff !important; border-bottom: 2px solid #00d4ff; }

/* ── Sidebar nav ────────────────────────────────────────────────────────────── */
[data-testid="stSidebarNavLink"] { padding: 0.3rem 0.7rem; border-radius: 4px; font-size: 0.8rem; }
[data-testid="stSidebarNavLink"]:hover { background: #131e35; }
[aria-current="page"] { background: #131e35; border-left: 2px solid #00d4ff; }

/* ── Select / inputs ────────────────────────────────────────────────────────── */
[data-baseweb="select"] > div { background: #0f1629; border-color: #1a2540; }
[data-testid="baseButton-secondary"] {
    background: #0f1629; border: 1px solid #1a2540; color: #b0bcd4; font-size: 0.78rem;
}

/* ── Status bar ─────────────────────────────────────────────────────────────── */
.status-bar {
    display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center;
    background: #0d1220; border: 1px solid #1a2540; border-radius: 5px;
    padding: 0.45rem 0.8rem; margin-bottom: 0.75rem; font-size: 0.72rem;
}
.status-item { color: #6b7a99; }
.status-item strong { color: #b0bcd4; }
.status-sep { color: #1a2540; }
.badge {
    display: inline-block; border-radius: 3px; padding: 0.1rem 0.45rem;
    font-size: 0.63rem; font-weight: 700; letter-spacing: 0.06em;
}
.badge-synthetic { background: rgba(255,140,66,0.2); color: #ff8c42; border: 1px solid #ff8c42; }
.badge-live      { background: rgba(0,227,150,0.2);  color: #00e396; border: 1px solid #00e396; }
.badge-historical{ background: rgba(0,212,255,0.2);  color: #00d4ff; border: 1px solid #00d4ff; }
.badge-derived   { background: rgba(84,110,122,0.2); color: #8892a4; border: 1px solid #546e7a; }

/* ── Page header ────────────────────────────────────────────────────────────── */
.page-header {
    border-left: 3px solid #00d4ff; padding: 0 0 0 0.8rem; margin-bottom: 0.75rem;
}
.page-header h1 { margin: 0 0 0.1rem; font-size: 1.2rem; font-weight: 700; color: #e8eaf0; }
.page-header .sub { margin: 0; font-size: 0.73rem; color: #6b7a99; }

/* ── Section label ──────────────────────────────────────────────────────────── */
.section-label {
    font-size: 0.64rem; text-transform: uppercase; letter-spacing: 0.09em;
    color: #6b7a99; font-weight: 600; margin: 0.75rem 0 0.3rem;
}

/* ── Info / warn card ───────────────────────────────────────────────────────── */
.info-card {
    background: #0f1629; border: 1px solid #1a2540; border-left: 3px solid #00d4ff;
    border-radius: 4px; padding: 0.55rem 0.85rem; font-size: 0.8rem; color: #8892a4; margin: 0.35rem 0;
}
.warn-card {
    background: #160d0d; border: 1px solid #ff4560; border-left: 3px solid #ff4560;
    border-radius: 4px; padding: 0.55rem 0.85rem; font-size: 0.8rem; color: #ff8888; margin: 0.35rem 0;
}
.synthetic-warning {
    background: rgba(255,140,66,0.08); border: 1px solid #ff8c42; border-left: 3px solid #ff8c42;
    border-radius: 4px; padding: 0.55rem 0.85rem; font-size: 0.78rem; color: #cc8844; margin: 0.35rem 0;
}
</style>
"""


def apply() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "") -> None:
    sub = f'<p class="sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f'<div class="page-header"><h1>{title}</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


def section(label: str) -> None:
    st.markdown(f'<p class="section-label">{label}</p>', unsafe_allow_html=True)


def info_card(text: str) -> None:
    st.markdown(f'<div class="info-card">{text}</div>', unsafe_allow_html=True)


def warn_card(text: str) -> None:
    st.markdown(f'<div class="warn-card">{text}</div>', unsafe_allow_html=True)


def no_data_warning(msg: str = "") -> None:
    """Show a clean 'no real data' card — never shows fake data."""
    text = msg or (
        "No real CAISO data available. "
        "Run <code>make ingest</code> to pull data from GridStatus."
    )
    st.markdown(f'<div class="warn-card">⚠ {text}</div>', unsafe_allow_html=True)


# Keep for backwards compatibility — pages still import this name
def synthetic_warning(text: str = "") -> None:
    no_data_warning(text)


def data_status_bar(node: str = "") -> None:
    """Render the compact global status bar using detected data status."""
    from dashboard.data_status import get_status
    s = get_status()

    badge_cls = "badge-live" if s.mode == "REAL_CAISO" else "badge-synthetic"
    date_range = (
        f"{s.date_min} → {s.date_max}" if s.date_min else "no data"
    )
    latest = s.latest_timestamp or "—"
    node_html = (
        f'<span class="status-item"><strong>Node:</strong> {node}</span>'
        f'<span class="status-sep">|</span>'
        if node else ""
    )
    miss_rt = s.missingness.get("rt_lmp", 0)
    miss_str = f"{miss_rt:.1f}%" if miss_rt else "0%"

    st.markdown(
        f"""
        <div class="status-bar">
          <span class="badge {badge_cls}">{s.mode}</span>
          <span class="status-sep">|</span>
          {node_html}
          <span class="status-item"><strong>Source:</strong> {s.source_label}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>Range:</strong> {date_range}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>Latest:</strong> {latest}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>Nodes:</strong> {s.node_count}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>RT Missing:</strong> {miss_str}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>DB:</strong> {s.db_mode}</span>
          <span class="status-sep">|</span>
          <span class="status-item"><strong>Ingested:</strong> {s.last_ingestion_time}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Chart layout defaults ─────────────────────────────────────────────────────

_BG   = "#0a0e1a"
_SURF = "#0f1629"
_GRID = "#1a2540"
_FONT = "#8892a4"
_TEXT = "#e8eaf0"

LAYOUT = dict(
    paper_bgcolor=_BG,
    plot_bgcolor=_SURF,
    font=dict(color=_FONT, family="Inter,system-ui,sans-serif", size=11),
    xaxis=dict(gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID, tickfont=dict(size=10)),
    yaxis=dict(gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID, tickfont=dict(size=10)),
    legend=dict(
        bgcolor="#0d1220", bordercolor=_GRID, borderwidth=1,
        font=dict(size=9, color=_FONT), orientation="h",
        yanchor="bottom", y=1.02, xanchor="left", x=0,
    ),
    margin=dict(l=44, r=16, t=38, b=32),
    hovermode="x unified",
    hoverlabel=dict(bgcolor="#131e35", bordercolor=_GRID, font=dict(color=_TEXT, size=11)),
    title=dict(font=dict(color=_TEXT, size=11, weight=600), x=0, xref="paper"),
)


def chart_layout(**overrides) -> dict:
    import copy
    base = copy.deepcopy(LAYOUT)
    for k, v in overrides.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


# ── Anomaly highlight helpers ─────────────────────────────────────────────────

def add_exhaustion_bands(fig, timestamps, exhaustion_scores, threshold: float = 2.0) -> None:
    """Shade intervals where exhaustion_score > threshold."""
    import numpy as np
    if not timestamps or not exhaustion_scores:
        return
    in_band = False
    band_start = None
    for ts, score in zip(timestamps, exhaustion_scores):
        s = score if score is not None else 0
        if s > threshold and not in_band:
            band_start = ts
            in_band = True
        elif s <= threshold and in_band:
            fig.add_vrect(
                x0=band_start, x1=ts,
                fillcolor=rgba(C_RED, 0.10), line_width=0,
                annotation_text="Exhaustion", annotation_position="top left",
                annotation_font=dict(size=8, color=C_RED),
            )
            in_band = False
    if in_band and band_start:
        fig.add_vrect(
            x0=band_start, x1=timestamps[-1],
            fillcolor=rgba(C_RED, 0.10), line_width=0,
        )


def add_negative_price_markers(fig, timestamps, lmp_values, y_ref=0) -> None:
    """Add scatter markers where RT LMP < 0."""
    neg_ts  = [t for t, v in zip(timestamps, lmp_values) if v is not None and v < 0]
    neg_val = [v for v in lmp_values if v is not None and v < 0]
    if neg_ts:
        import plotly.graph_objects as go
        fig.add_trace(go.Scatter(
            x=neg_ts, y=neg_val, mode="markers",
            marker=dict(symbol="circle", size=5, color=C_CYAN, opacity=0.8),
            name="Neg Price",
            hovertemplate="Neg: $%{y:.1f}<extra></extra>",
        ))
