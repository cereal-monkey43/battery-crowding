"""
Weather data ingestion. Open-Meteo (free, no key) is the default.
NOAA HRRR is optional and requires AWS S3 access.
"""
from __future__ import annotations

import pandas as pd
import polars as pl
from tenacity import retry, stop_after_attempt, wait_exponential

from app.utils.config import settings
from app.utils.logging import logger

# CAISO representative grid coordinates
CAISO_GRID_COORDS = [
    {"name": "NorCal", "lat": 37.77, "lon": -122.42},
    {"name": "SoCal", "lat": 34.05, "lon": -118.24},
    {"name": "Central", "lat": 36.75, "lon": -119.77},
]


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def fetch_weather(start: str, end: str) -> pl.DataFrame:
    """Fetch weather data. Returns empty DataFrame if unavailable."""
    provider = settings.weather_provider.lower()
    try:
        if provider == "open-meteo":
            return _fetch_open_meteo(start, end)
        else:
            logger.warning("Unknown weather provider, using open-meteo", provider=provider)
            return _fetch_open_meteo(start, end)
    except Exception as e:
        logger.warning("Weather fetch failed, continuing without", error=str(e))
        return pl.DataFrame()


def _fetch_open_meteo(start: str, end: str) -> pl.DataFrame:
    import requests

    all_dfs = []
    for loc in CAISO_GRID_COORDS:
        url = "https://archive-api.open-meteo.com/v1/archive"
        params = {
            "latitude": loc["lat"],
            "longitude": loc["lon"],
            "start_date": start,
            "end_date": end,
            "hourly": "temperature_2m,wind_speed_10m,cloud_cover,shortwave_radiation",
            "timezone": "UTC",
        }
        resp = requests.get(url, params=params, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        df = pd.DataFrame({
            "timestamp_utc": pd.to_datetime(hourly.get("time", []), utc=True),
            f"temp_{loc['name'].lower()}": hourly.get("temperature_2m", []),
            f"wind_{loc['name'].lower()}": hourly.get("wind_speed_10m", []),
            f"cloud_{loc['name'].lower()}": hourly.get("cloud_cover", []),
            f"solar_rad_{loc['name'].lower()}": hourly.get("shortwave_radiation", []),
        })
        all_dfs.append(df)

    if not all_dfs:
        return pl.DataFrame()

    merged = all_dfs[0]
    for df in all_dfs[1:]:
        merged = merged.merge(df, on="timestamp_utc", how="outer")

    merged["temperature_avg"] = merged[[c for c in merged.columns if c.startswith("temp_")]].mean(axis=1)
    merged["wind_speed_avg"] = merged[[c for c in merged.columns if c.startswith("wind_")]].mean(axis=1)
    merged["cloud_cover_avg"] = merged[[c for c in merged.columns if c.startswith("cloud_")]].mean(axis=1)
    merged["solar_irradiance_avg"] = merged[[c for c in merged.columns if c.startswith("solar_rad_")]].mean(axis=1)

    keep = ["timestamp_utc", "temperature_avg", "wind_speed_avg", "cloud_cover_avg", "solar_irradiance_avg"]
    return pl.from_pandas(merged[keep])


def save_weather(df: pl.DataFrame) -> None:
    if df.is_empty():
        return
    out_dir = settings.parquet_dir / "weather"
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_min = str(df["timestamp_utc"].min())[:10]
    ts_max = str(df["timestamp_utc"].max())[:10]
    df.write_parquet(out_dir / f"{ts_min}_{ts_max}.parquet")
    logger.info("Saved weather parquet", rows=len(df))
