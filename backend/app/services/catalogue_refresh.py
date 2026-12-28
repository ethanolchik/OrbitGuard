"""Load the latest orbits, then screen every satellite against every other."""
from __future__ import annotations

import asyncio
import logging
from threading import Lock

from sqlalchemy.orm import Session

from ..config import settings
from .ingest_service import IngestService
from .propagate_engine import PropagateEngine
from .screening_engine import ScreeningEngine

logger = logging.getLogger(__name__)

_refresh_lock = Lock()


def is_refreshing() -> bool:
    return _refresh_lock.locked()


def _screen() -> int:
    # Its own session: this runs in a worker thread.
    from ..db import SessionLocal

    db = SessionLocal()
    try:
        days = settings.catalogue_screen_days
        engine = ScreeningEngine(db, PropagateEngine(days, settings.propagation_resolution_seconds))
        return engine.screen_catalogue(days)
    finally:
        db.close()


async def refresh_catalogue(db: Session) -> int | None:
    """Returns the number of satellites loaded, or None if a refresh was already running."""
    if not _refresh_lock.acquire(blocking=False):
        return None
    try:
        count = await IngestService(db).ingest_latest_tles()
        pairs = await asyncio.to_thread(_screen)
        logger.info("Refreshed %s satellites, %s close pairs", count, pairs)
        return count
    finally:
        _refresh_lock.release()
