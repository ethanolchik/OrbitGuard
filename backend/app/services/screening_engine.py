from __future__ import annotations

import logging
from datetime import datetime, timedelta
from time import perf_counter
from typing import Callable
from time import sleep

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from ..models import ConjunctionEvent, TLERecord
from .bplane_analysis import compute_bplane
from .close_pairs import find_close_pairs
from .covariance_handler import estimate_covariance_from_tle, project_covariance_to_bplane
from .orbital_constants import classify_risk, DEFAULT_HBR_KM
from .pc_calculator import compute_pc_foster, compute_pc_chan, compute_pc_monte_carlo
from .propagate_engine import PropagateEngine
from .tca_finder import find_tca_from_states

logger = logging.getLogger(__name__)


# How far either side of the closest approach the stored paths run.
TRAJECTORY_MINUTES = 45


class ScreeningEngine:
    """Finds close approaches and stores each one twice, once from each satellite's
    side, so every satellite has a complete list of its own."""

    def __init__(self, db: Session, propagate_engine: PropagateEngine):
        self.db = db
        self.propagate_engine = propagate_engine

    def find_conjunctions(
        self,
        defended_norad_id: int,
        days: int = 3,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> list[ConjunctionEvent]:
        """Screen one satellite against every other."""
        records = self._load_records()
        if all(record.norad_id != defended_norad_id for record in records):
            logger.warning("Screening aborted: defended asset %s not found", defended_norad_id)
            return []
        self._screen(records, days, defended_norad_id, progress_callback)
        return list(
            self.db.execute(
                select(ConjunctionEvent).where(ConjunctionEvent.defended_norad_id == defended_norad_id)
            ).scalars()
        )

    def screen_catalogue(self, days: int = 3) -> int:
        """Screen every satellite against every other. Returns the number of close pairs."""
        return self._screen(self._load_records(), days)

    def _load_records(self) -> list[TLERecord]:
        return list(self.db.execute(select(TLERecord).order_by(TLERecord.norad_id)).scalars())

    def _screen(
        self,
        records: list[TLERecord],
        days: int,
        only_norad_id: int | None = None,
        progress_callback: Callable[[int, int, int], None] | None = None,
    ) -> int:
        started_at = perf_counter()
        only = None
        if only_norad_id is not None:
            only = next(i for i, record in enumerate(records) if record.norad_id == only_norad_id)
        others = len(records) - 1

        passes = find_close_pairs(
            [(record.line1, record.line2) for record in records],
            datetime.utcnow(),
            days,
            only=only,
            keep_coorbiting=[i for i, record in enumerate(records) if record.is_synthetic],
            progress=(
                None
                if progress_callback is None
                else lambda done, hits: progress_callback(int(done * others), others, hits)
            ),
        )
        events = []
        for close in passes:
            events += self._events_for_pass(records[close.first], records[close.second], close.tca)
        self._store_events(events, only_norad_id)
        logger.info(
            "Screening complete: satellites=%s only=%s days=%s close_pairs=%s total_s=%.1f",
            len(records),
            only_norad_id,
            days,
            len(passes),
            perf_counter() - started_at,
        )
        return len(passes)

    def _store_events(self, events: list[ConjunctionEvent], only_norad_id: int | None) -> None:
        """Replace stored events, keeping the row of any pair that is still close.

        Open pages and running avoidance plans refer to events by id.
        """
        columns = [c.key for c in ConjunctionEvent.__table__.columns if c.key != "id"]
        attempts = 3
        for attempt in range(attempts):
            try:
                query = select(ConjunctionEvent)
                if only_norad_id is not None:
                    query = query.where(
                        or_(
                            ConjunctionEvent.defended_norad_id == only_norad_id,
                            ConjunctionEvent.intruder_norad_id == only_norad_id,
                        )
                    )
                stored = {
                    (row.defended_norad_id, row.intruder_norad_id): row
                    for row in self.db.execute(query).scalars()
                }
                for event in events:
                    row = stored.pop((event.defended_norad_id, event.intruder_norad_id), None)
                    if row is None:
                        self.db.add(ConjunctionEvent(**{c: getattr(event, c) for c in columns}))
                    else:
                        for column in columns:
                            setattr(row, column, getattr(event, column))
                for row in stored.values():
                    self.db.delete(row)
                self.db.commit()
                return
            except OperationalError as exc:
                self.db.rollback()
                if "database is locked" not in str(exc).lower() or attempt == attempts - 1:
                    raise
                sleep(0.5 * (attempt + 1))

    def _events_for_pass(
        self, first: TLERecord, second: TLERecord, near: datetime
    ) -> list[ConjunctionEvent]:
        """The event from each satellite's side, for a pass around ``near``."""
        start = near - timedelta(minutes=TRAJECTORY_MINUTES)
        window = timedelta(minutes=2 * TRAJECTORY_MINUTES)
        first_path = self.propagate_engine.propagate(first.line1, first.line2, start, window)
        second_path = self.propagate_engine.propagate(second.line1, second.line2, start, window)
        if len(first_path) != len(second_path) or not first_path:
            return []  # One of the orbits decays inside the window.
        return [
            self._build_event(first, second, first_path, second_path, near),
            self._build_event(second, first, second_path, first_path, near),
        ]

    def _build_event(
        self,
        defended_tle: TLERecord,
        intruder_tle: TLERecord,
        defended_samples: list[dict],
        intruder_samples: list[dict],
        near: datetime,
    ) -> ConjunctionEvent:
        # Look only next to the pass: the path also covers earlier ones, possibly already over.
        start = near - timedelta(minutes=TRAJECTORY_MINUTES)
        resolution = self.propagate_engine.resolution_seconds
        middle = round(TRAJECTORY_MINUTES * 60 / resolution)
        nearby = slice(max(0, middle - 2), middle + 3)

        def states(samples: list[dict], key: str) -> np.ndarray:
            return np.array([sample[key] for sample in samples[nearby]])

        tca = find_tca_from_states(
            np.arange(len(defended_samples))[nearby] * float(resolution),
            states(defended_samples, "position_km"),
            states(defended_samples, "velocity_kms"),
            states(intruder_samples, "position_km"),
            states(intruder_samples, "velocity_kms"),
            start,
        )
        miss_distance = tca.miss_distance_km
        rel_speed = tca.relative_speed_kms
        risk_tier = self._risk_tier(miss_distance)

        # Phase 3: B-plane analysis
        bplane = compute_bplane(tca)

        # Phase 4: Covariance estimation from TLE quality
        from sgp4.api import Satrec
        sat_d = Satrec.twoline2rv(defended_tle.line1, defended_tle.line2)
        sat_i = Satrec.twoline2rv(intruder_tle.line1, intruder_tle.line2)

        epoch_age_d = max(0.0, (datetime.utcnow() - defended_tle.updated_at).total_seconds() / 86400.0)
        epoch_age_i = max(0.0, (datetime.utcnow() - intruder_tle.updated_at).total_seconds() / 86400.0)

        cov_d = estimate_covariance_from_tle(sat_d.bstar, epoch_age_d)
        cov_i = estimate_covariance_from_tle(sat_i.bstar, epoch_age_i)

        # Phase 5: Probability of Collision
        cov_bp = project_covariance_to_bplane(cov_d.cov_3x3_pos, cov_i.cov_3x3_pos, bplane)
        miss_bp = np.array([bplane.b_dot_t_km, bplane.b_dot_r_km])

        pc_foster_result = compute_pc_foster(miss_bp, cov_bp, DEFAULT_HBR_KM)
        pc_chan_result = compute_pc_chan(miss_distance, cov_bp, DEFAULT_HBR_KM)
        pc_mc_result = compute_pc_monte_carlo(miss_bp, cov_bp, DEFAULT_HBR_KM, n_samples=5000, seed=42)

        risk_level = classify_risk(pc_foster_result.pc)

        return ConjunctionEvent(
            defended_norad_id=defended_tle.norad_id,
            intruder_norad_id=intruder_tle.norad_id,
            tca_utc=tca.tca_epoch,
            miss_distance_km=miss_distance,
            relative_velocity_kms=rel_speed,
            created_at=datetime.utcnow(),
            risk_tier=risk_tier,
            pre_trajectory=defended_samples,
            intruder_trajectory=intruder_samples,
            # High-fidelity fields
            propagation_method="sgp4",
            covariance_source=cov_d.source,
            tca_miss_vector_km=tca.miss_vector_km.tolist(),
            tca_relative_speed_kms=rel_speed,
            b_dot_t_km=bplane.b_dot_t_km,
            b_dot_r_km=bplane.b_dot_r_km,
            b_magnitude_km=bplane.b_magnitude_km,
            pc_foster=pc_foster_result.pc,
            pc_chan=pc_chan_result.pc,
            pc_monte_carlo=pc_mc_result.pc,
            pc_monte_carlo_ci_low=pc_mc_result.ci_low,
            pc_monte_carlo_ci_high=pc_mc_result.ci_high,
            pc_method_used="foster",
            risk_level=risk_level.value,
            hard_body_radius_km=DEFAULT_HBR_KM,
            covariance_primary_6x6=cov_d.cov_6x6.flatten().tolist(),
            covariance_secondary_6x6=cov_i.cov_6x6.flatten().tolist(),
        )

    @staticmethod
    def _risk_tier(miss_distance_km: float) -> str:
        if miss_distance_km < 1.0:
            return "High"
        if miss_distance_km < 5.0:
            return "Medium"
        return "Low"
