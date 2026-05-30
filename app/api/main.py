"""FlexTrap FastAPI application."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import (
    routes_health,
    routes_nodes,
    routes_flexibility,
    routes_regimes,
    routes_backtests,
    routes_findings,
)
from app.utils.logging import logger

app = FastAPI(
    title="FlexTrap API",
    description="Power-market microstructure platform for detecting flexibility exhaustion",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_health.router)
app.include_router(routes_nodes.router, prefix="/nodes")
app.include_router(routes_flexibility.router, prefix="/flexibility")
app.include_router(routes_regimes.router, prefix="/regimes")
app.include_router(routes_backtests.router, prefix="/backtests")
app.include_router(routes_findings.router, prefix="/findings")


@app.get("/market/overview")
async def market_overview():
    """Latest system-level market summary."""
    from app.utils.config import settings
    from pathlib import Path
    import polars as pl

    p = settings.parquet_dir / "fuelmix"
    if not p.exists():
        return {"error": "No fuelmix data"}

    files = list(p.glob("*.parquet"))
    if not files:
        return {"error": "No fuelmix data"}

    df = pl.concat([pl.read_parquet(f) for f in sorted(files)[-2:]])
    latest = df.sort("timestamp_utc").tail(1).to_dicts()
    return {"latest": latest[0] if latest else {}}


@app.on_event("startup")
async def startup():
    logger.info("FlexTrap API starting up")


@app.on_event("shutdown")
async def shutdown():
    logger.info("FlexTrap API shutting down")
