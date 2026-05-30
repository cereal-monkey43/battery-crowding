from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from fastapi import APIRouter, HTTPException

from app.utils.config import settings

router = APIRouter()


@router.get("/latest")
async def latest_findings():
    json_path = settings.parquet_dir / "findings" / "latest.json"
    parquet_path = settings.parquet_dir / "findings" / "latest.parquet"

    if json_path.exists():
        with open(json_path) as f:
            return json.load(f)

    if parquet_path.exists():
        df = pl.read_parquet(parquet_path)
        return {"findings": df.to_dicts()}

    raise HTTPException(404, "No findings generated yet. Run the research pipeline first.")
