"""Build the 2009 Iridium 33 / Cosmos 2251 example shown in the frontend.

Runs OrbitGuard's own propagation, closest-approach and probability code on the
last orbit data published before the collision, and writes the result as JSON so
the example needs no backend.

Usage: python scripts/build_collision_example.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, jday

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.bplane_analysis import compute_bplane  # noqa: E402
from app.services.covariance_handler import (  # noqa: E402
    estimate_covariance_from_tle,
    project_covariance_to_bplane,
)
from app.services.avoidance_simulator import _DV_LADDER, _SAFETY_MISS_FLOOR_KM  # noqa: E402
from app.services.maneuver_planner import BURN_DIRECTIONS, apply_impulsive_burn_sgp4  # noqa: E402
from app.services.orbital_constants import DEFAULT_HBR_KM  # noqa: E402
from app.services.pc_calculator import compute_pc_foster  # noqa: E402
from app.services.propagate_engine import PropagateEngine  # noqa: E402
from app.services.screening_engine import ScreeningEngine  # noqa: E402
from app.services.tca_finder import TCAResult, find_tca_from_states  # noqa: E402

OUTPUT = ROOT / "frontend" / "lib" / "collisionExample.json"
FRAME_SECONDS = 60
HALF_WINDOW_MINUTES = 50
BURN_LEAD_HOURS = 12  # Leaves time for the orbit data to have been published first.

IRIDIUM_33 = (
    "Iridium 33",
    "1 24946U 97051C   09040.78448243 +.00000153 +00000-0 +47668-4 0 09994",
    "2 24946 086.3994 121.7028 0002288 085.1644 274.9812 14.34219863597336",
)
COSMOS_2251 = (
    "Cosmos 2251",
    "1 22675U 93036A   09040.49834364 -.00000001 +00000-0 +95251-5 0 09996",
    "2 22675 074.0355 019.4646 0016027 098.7014 261.5952 14.31135643817415",
)


def _states(samples: list[dict], key: str) -> np.ndarray:
    return np.array([sample[key] for sample in samples])


def _julian(moment: datetime) -> tuple[float, float]:
    seconds = moment.second + moment.microsecond / 1e6
    return jday(moment.year, moment.month, moment.day, moment.hour, moment.minute, seconds)


def _frames(states: np.ndarray) -> list[list[float]]:
    return [[round(v, 4) for v in s[:3]] + [round(v, 7) for v in s[3:]] for s in states.tolist()]


def _collision_probability(tca: TCAResult, covariances: list[np.ndarray]) -> float:
    bplane = compute_bplane(tca)
    covariance = project_covariance_to_bplane(covariances[0], covariances[1], bplane)
    miss = np.array([bplane.b_dot_t_km, bplane.b_dot_r_km])
    return float(f"{compute_pc_foster(miss, covariance, DEFAULT_HBR_KM).pc:.3g}")


def _burned_states(burn_epoch: datetime, delta_v_rtn_mps: np.ndarray) -> np.ndarray:
    hours = BURN_LEAD_HOURS + HALF_WINDOW_MINUTES / 60
    samples = apply_impulsive_burn_sgp4(
        IRIDIUM_33[1], IRIDIUM_33[2], burn_epoch, delta_v_rtn_mps, hours + 1 / 60, FRAME_SECONDS
    )
    first = BURN_LEAD_HOURS * 60 - HALF_WINDOW_MINUTES
    window = samples[first : first + 2 * HALF_WINDOW_MINUTES + 1]
    return np.array([s["position_km"] + s["velocity_kms"] for s in window])


def _reroute(
    tca: TCAResult, iridium: np.ndarray, cosmos: np.ndarray, covariances: list[np.ndarray]
) -> dict:
    """Smallest speed change on the planner's ladder that clears its safety distance."""
    burn_epoch = tca.tca_epoch - timedelta(hours=BURN_LEAD_HOURS)
    window_start = tca.tca_epoch - timedelta(minutes=HALF_WINDOW_MINUTES)
    times = np.arange(len(iridium)) * float(FRAME_SECONDS)
    unburned = _burned_states(burn_epoch, np.zeros(3))

    for delta_v in _DV_LADDER:
        options = []
        for direction in ("prograde", "retrograde"):
            burned = _burned_states(burn_epoch, BURN_DIRECTIONS[direction] * delta_v)
            # Apply only the burn's effect, so both paths share the same SGP4 baseline.
            states = iridium + burned - unburned
            passed = find_tca_from_states(
                times, states[:, :3], states[:, 3:], cosmos[:, :3], cosmos[:, 3:], window_start
            )
            if passed is not None:
                options.append((passed.miss_distance_km, direction, passed, states))
        miss, direction, passed, states = max(options, key=lambda option: option[0])
        if miss >= _SAFETY_MISS_FLOOR_KM:
            return {
                "direction": direction,
                "delta_v_mps": delta_v,
                "burn_lead_hours": BURN_LEAD_HOURS,
                "tca_offset_seconds": round((passed.tca_epoch - tca.tca_epoch).total_seconds(), 3),
                "miss_distance_km": round(miss, 2),
                "risk_tier": ScreeningEngine._risk_tier(miss),
                "pc_foster": _collision_probability(passed, covariances),
                "frames": _frames(states),
            }
    raise RuntimeError("No burn on the ladder clears the safety distance")


def build() -> dict:
    start = datetime(2009, 2, 10, 16, 0)
    engine = PropagateEngine(horizon_days=2 / 24, resolution_seconds=10)
    first = engine.propagate(IRIDIUM_33[1], IRIDIUM_33[2], start=start)
    second = engine.propagate(COSMOS_2251[1], COSMOS_2251[2], start=start)
    tca = find_tca_from_states(
        np.arange(len(first)) * 10.0,
        _states(first, "position_km"),
        _states(first, "velocity_kms"),
        _states(second, "position_km"),
        _states(second, "velocity_kms"),
        start,
    )
    if tca is None:
        raise RuntimeError("No closest approach found")

    jd, fr = _julian(tca.tca_epoch)
    covariances = []
    states = []
    for name, line1, line2 in (IRIDIUM_33, COSMOS_2251):
        record = Satrec.twoline2rv(line1, line2)
        age_days = (jd + fr) - (record.jdsatepoch + record.jdsatepochF)
        covariances.append(estimate_covariance_from_tle(record.bstar, age_days).cov_3x3_pos)
        rows = []
        for minute in range(-HALF_WINDOW_MINUTES, HALF_WINDOW_MINUTES + 1):
            moment = tca.tca_epoch + timedelta(seconds=minute * FRAME_SECONDS)
            error, position, velocity = record.sgp4(*_julian(moment))
            if error:
                raise RuntimeError(f"SGP4 error {error} for {name}")
            rows.append([*position, *velocity])
        states.append(np.array(rows))

    return {
        "tca_utc": tca.tca_epoch.isoformat(timespec="milliseconds") + "Z",
        "miss_distance_km": round(tca.miss_distance_km, 3),
        "relative_speed_kms": round(tca.relative_speed_kms, 2),
        "risk_tier": ScreeningEngine._risk_tier(tca.miss_distance_km),
        "pc_foster": _collision_probability(tca, covariances),
        "frame_seconds": FRAME_SECONDS,
        "first_frame_seconds": -HALF_WINDOW_MINUTES * FRAME_SECONDS,
        "satellites": [
            {"norad_id": int(line2[2:7]), "name": name, "frames": _frames(rows)}
            for (name, _, line2), rows in zip((IRIDIUM_33, COSMOS_2251), states, strict=True)
        ],
        "reroute": _reroute(tca, *states, covariances),
    }


if __name__ == "__main__":
    OUTPUT.write_text(json.dumps(build(), separators=(",", ":")) + "\n")
    print(f"Wrote {OUTPUT.relative_to(ROOT)}")
