"""Find every close approach in a set of satellites.

Positions are sampled once a minute, but two satellites can close by 900 km in
that time. So a sample only has to come within reach of a close approach; the
approach itself is then solved for between the samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable, Collection, Sequence

import numpy as np
from sgp4.api import Satrec, SatrecArray

from .orbital_constants import GM_EARTH_KM3_S2, R_EARTH_KM
from .tca_finder import refine_crossings, to_julian

STEP_SECONDS = 60.0
CHUNK_SAMPLES = 360
MAX_CLOSING_SPEED_KMS = 16.0
# Room for curvature the straight-line estimate ignores over half a step.
ESTIMATE_MARGIN_KM = 20.0
# Mean orbital elements differ from the true altitude by up to about this much.
ALTITUDE_MARGIN_KM = 30.0
# Docked or formation-flying spacecraft are close on purpose, not a hazard.
MIN_RELATIVE_SPEED_KMS = 0.05


@dataclass(frozen=True)
class ClosePass:
    first: int
    second: int
    tca: datetime
    miss_distance_km: float
    relative_speed_kms: float


def _altitude_range(sat: Satrec) -> tuple[float, float]:
    semi_major = (GM_EARTH_KM3_S2 / (sat.no_kozai / 60.0) ** 2) ** (1.0 / 3.0)
    return semi_major * (1 - sat.ecco) - R_EARTH_KM, semi_major * (1 + sat.ecco) - R_EARTH_KM


def find_close_pairs(
    tles: Sequence[tuple[str, str]],
    start: datetime,
    days: float,
    threshold_km: float = 10.0,
    only: int | None = None,
    keep_coorbiting: Collection[int] = (),
    progress: Callable[[float, int], None] | None = None,
) -> list[ClosePass]:
    """Return the closest pass of every pair that comes within ``threshold_km``.

    ``only`` limits the search to pairs including that satellite. Pairs that barely
    move relative to each other are dropped unless one is in ``keep_coorbiting``.
    """
    satellites = [Satrec.twoline2rv(*tle) for tle in tles]
    if len(satellites) < 2:
        return []
    low, high = np.array([_altitude_range(sat) for sat in satellites]).T
    margin = threshold_km + ALTITUDE_MARGIN_KM
    keep = np.zeros(len(satellites), dtype=bool)
    keep[list(keep_coorbiting)] = True
    array = SatrecArray(satellites)

    dt = STEP_SECONDS
    reach = MAX_CLOSING_SPEED_KMS * dt / 2 + threshold_km + ESTIMATE_MARGIN_KM
    total = int(days * 86400 / dt) + 1
    best: dict[tuple[int, int], ClosePass] = {}

    def record(i: int, j: int, seconds: float, miss: float, speed: float) -> None:
        key = (i, j)
        if miss <= threshold_km and (key not in best or miss < best[key].miss_distance_km):
            best[key] = ClosePass(i, j, start + timedelta(seconds=seconds), miss, speed)

    for begin in range(0, max(1, total - 2), CHUNK_SAMPLES):
        # Two extra samples so no approach is lost where chunks meet.
        offsets = np.arange(begin, min(begin + CHUNK_SAMPLES + 2, total)) * dt
        jd, fr = to_julian(start)
        errors, positions, velocities = array.sgp4(np.full(len(offsets), jd), fr + offsets / 86400.0)
        positions[errors != 0] = np.nan

        for i in range(len(satellites)) if only is None else [only]:
            others = np.arange(i + 1, len(satellites)) if only is None else np.delete(np.arange(len(satellites)), i)
            others = others[(low[others] <= high[i] + margin) & (high[others] >= low[i] - margin)]
            if not len(others):
                continue
            separation = positions[others] - positions[i]
            squared = np.einsum("ijk,ijk->ij", separation, separation)

            for row in np.flatnonzero(keep[others] | keep[i]):
                if not np.isnan(squared[row]).all():
                    k, j = int(np.nanargmin(squared[row])), int(others[row])
                    speed = float(np.linalg.norm(velocities[j, k] - velocities[i, k]))
                    record(i, j, offsets[k], float(np.sqrt(squared[row, k])), speed)

            rows, ks = np.nonzero(squared[:, 1:-1] < reach * reach)
            ks += 1
            r = separation[rows, ks]
            v = velocities[others[rows], ks] - velocities[i, ks]
            speed_squared = np.einsum("ij,ij->i", v, v)
            moving = speed_squared > MIN_RELATIVE_SPEED_KMS**2
            t = -np.einsum("ij,ij->i", r, v) / np.where(moving, speed_squared, 1.0)
            estimate = np.linalg.norm(r + v * t[:, None], axis=1)
            near = moving & (np.abs(t) <= 0.55 * dt) & (estimate <= threshold_km + ESTIMATE_MARGIN_KM)
            rows, ks = rows[near], ks[near]
            if not len(rows):
                continue

            js = others[rows]
            fraction, r, v = refine_crossings(
                2 * dt,
                separation[rows, ks - 1],
                velocities[js, ks - 1] - velocities[i, ks - 1],
                separation[rows, ks + 1],
                velocities[js, ks + 1] - velocities[i, ks + 1],
            )
            for j, k, u, miss, speed in zip(
                js, ks, fraction, np.linalg.norm(r, axis=1), np.linalg.norm(v, axis=1), strict=True
            ):
                record(i, int(j), float(offsets[k - 1] + u * 2 * dt), float(miss), float(speed))

        if progress is not None:
            progress(min(1.0, (begin + CHUNK_SAMPLES) / total), len(best))

    return sorted(best.values(), key=lambda close: close.miss_distance_km)
