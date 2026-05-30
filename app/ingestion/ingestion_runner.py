"""
Ingests real CAISO data for a date range and saves to parquet.

No synthetic fallback. Requires GRIDSTATUS_API_KEY in .env.
Default window: 62 days ending 2 days before today (GridStatus has a 2-day lag on RT settlement).
"""
from __future__ import annotations

import argparse
from datetime import date, timedelta

from app.ingestion.caiso_lmp import fetch_da_lmp, fetch_rt_lmp, save_lmp
from app.ingestion.caiso_load import fetch_load, save_load
from app.ingestion.caiso_fuelmix import fetch_fuelmix, save_fuelmix
from app.ingestion.caiso_batteries import fetch_battery_data, save_battery_data
from app.ingestion.caiso_curtailment import fetch_curtailment, save_curtailment
from app.utils.config import settings
from app.utils.logging import logger
from app.utils.time import date_range_chunks


def run_ingestion(start: str, end: str, chunk_days: int = 7) -> None:
    """
    Ingest real CAISO data for [start, end] in chunk_days-day windows.
    Requires GRIDSTATUS_API_KEY in environment / .env.
    Raises RuntimeError if the API key is missing.
    """
    if not settings.gridstatus_api_key:
        raise RuntimeError(
            "GRIDSTATUS_API_KEY is not set. "
            "Add it to .env and re-run. No synthetic fallback is available."
        )

    chunks = date_range_chunks(start, end, chunk_days=chunk_days)
    logger.info("Starting real CAISO ingestion", start=start, end=end, chunks=len(chunks))

    for chunk_start, chunk_end in chunks:
        logger.info("Processing chunk", start=chunk_start, end=chunk_end)

        try:
            da_lmp = fetch_da_lmp(chunk_start, chunk_end)
            if not da_lmp.is_empty():
                save_lmp(da_lmp, market="DAM")
        except Exception as e:
            logger.error("DA LMP ingestion failed", chunk=chunk_start, error=str(e))

        try:
            rt_lmp = fetch_rt_lmp(chunk_start, chunk_end)
            if not rt_lmp.is_empty():
                save_lmp(rt_lmp, market="RTM")
        except Exception as e:
            logger.error("RT LMP ingestion failed", chunk=chunk_start, error=str(e))

        try:
            load_df = fetch_load(chunk_start, chunk_end)
            if not load_df.is_empty():
                save_load(load_df)
        except Exception as e:
            logger.error("Load ingestion failed", chunk=chunk_start, error=str(e))

        try:
            fuelmix_df = fetch_fuelmix(chunk_start, chunk_end)
            if not fuelmix_df.is_empty():
                save_fuelmix(fuelmix_df)
        except Exception as e:
            logger.error("Fuel mix ingestion failed", chunk=chunk_start, error=str(e))

        try:
            battery_df = fetch_battery_data(chunk_start, chunk_end)
            save_battery_data(battery_df)
        except Exception as e:
            logger.error("Battery ingestion failed", chunk=chunk_start, error=str(e))

        try:
            curtailment_df = fetch_curtailment(chunk_start, chunk_end)
            save_curtailment(curtailment_df)
        except Exception as e:
            logger.error("Curtailment ingestion failed", chunk=chunk_start, error=str(e))

    logger.info("Ingestion complete", start=start, end=end)


def run_daily() -> None:
    yesterday = str(date.today() - timedelta(days=1))
    run_ingestion(yesterday, yesterday, chunk_days=1)


if __name__ == "__main__":
    today     = date.today()
    default_end   = str(today - timedelta(days=2))   # 2 days lag for data availability
    default_start = str(today - timedelta(days=62))  # ~60 trading days

    parser = argparse.ArgumentParser(description="FlexTrap real CAISO data ingestion")
    parser.add_argument("--start", default=default_start, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",   default=default_end,   help="End date YYYY-MM-DD")
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--daily", action="store_true", help="Ingest yesterday only")
    args = parser.parse_args()

    if args.daily:
        run_daily()
    else:
        run_ingestion(args.start, args.end, args.chunk_days)
