"""Screening must catch fast passes that happen between the once-a-minute samples."""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_collision_example import COSMOS_2251, IRIDIUM_33  # noqa: E402

from app.api import _asset_events_in_window, _select_satellite_ids_with_pairs  # noqa: E402
from app.db import Base  # noqa: E402
from app.models import ConjunctionEvent, TLERecord  # noqa: E402
from app.services import screening_engine  # noqa: E402
from app.services.close_pairs import find_close_pairs  # noqa: E402
from app.services.propagate_engine import PropagateEngine  # noqa: E402
from app.services.screening_engine import ScreeningEngine  # noqa: E402

PAIR = [IRIDIUM_33[1:], COSMOS_2251[1:]]
COLLISION = datetime(2009, 2, 10, 16, 55, 59, 800000)


@pytest.mark.parametrize("shift", range(0, 60, 7))
def test_finds_the_2009_collision_wherever_the_samples_fall(shift):
    start = COLLISION - timedelta(hours=20, seconds=shift)
    (close,) = find_close_pairs(PAIR, start, days=1)
    assert close.miss_distance_km == pytest.approx(0.698, abs=0.01)
    assert abs((close.tca - COLLISION).total_seconds()) < 0.05


def test_finds_a_pass_where_two_chunks_of_samples_meet():
    for samples in (359, 360, 361):
        start = COLLISION - timedelta(minutes=samples, seconds=20)
        assert len(find_close_pairs(PAIR, start, days=1)) == 1


def test_only_limits_the_search_to_one_satellite():
    start = COLLISION - timedelta(hours=1)
    assert len(find_close_pairs([*PAIR, PAIR[0]], start, days=0.1, only=1)) == 2


def test_formation_flying_is_ignored_unless_asked_for():
    start = COLLISION - timedelta(hours=1)
    assert find_close_pairs([PAIR[0], PAIR[0]], start, days=0.1) == []
    assert len(find_close_pairs([PAIR[0], PAIR[0]], start, days=0.1, keep_coorbiting=[1])) == 1


class _BeforeTheCollision(datetime):
    @classmethod
    def utcnow(cls):
        return COLLISION - timedelta(hours=10)


@pytest.fixture()
def db(monkeypatch):
    monkeypatch.setattr(screening_engine, "datetime", _BeforeTheCollision)
    monkeypatch.setattr("app.api.datetime", _BeforeTheCollision)
    engine = create_engine(
        "sqlite:///:memory:", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(engine)
    with sessionmaker(bind=engine, autoflush=False)() as session:
        for norad_id, (name, line1, line2) in ((24946, IRIDIUM_33), (22675, COSMOS_2251)):
            session.add(
                TLERecord(
                    norad_id=norad_id, name=name, line1=line1, line2=line2,
                    inclination_deg=float(line2[8:16]), mean_motion=float(line2[52:63]),
                )
            )
        session.commit()
        yield session


def test_whole_catalogue_screening_flags_both_satellites(db):
    engine = ScreeningEngine(db, PropagateEngine(3, 60))
    assert engine.screen_catalogue(3) == 1

    for norad_id in (24946, 22675):
        (event,) = _asset_events_in_window(db, norad_id, 3)
        assert event.defended_norad_id == norad_id
        assert event.risk_tier == "High"
        assert event.miss_distance_km == pytest.approx(0.698, abs=0.01)
        assert len(event.pre_trajectory) == len(event.intruder_trajectory) == 91
    _, links = _select_satellite_ids_with_pairs(db, 500)
    assert len(links) == 1  # One line on the globe, not one from each side.


def test_screening_again_keeps_event_ids_and_clears_passes_that_are_gone(db):
    engine = ScreeningEngine(db, PropagateEngine(3, 60))
    engine.screen_catalogue(3)
    before = set(db.scalars(select(ConjunctionEvent.id)))
    engine.find_conjunctions(24946, 3)
    engine.screen_catalogue(3)
    assert set(db.scalars(select(ConjunctionEvent.id))) == before

    db.delete(db.scalars(select(TLERecord).where(TLERecord.norad_id == 22675)).one())
    db.commit()
    engine.screen_catalogue(3)
    assert db.scalars(select(ConjunctionEvent)).all() == []
