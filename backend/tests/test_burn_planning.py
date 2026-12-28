"""The planner must open the gap between satellites, with no more fuel than it needs."""
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
from sgp4.api import Satrec

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from build_collision_example import IRIDIUM_33  # noqa: E402
from test_close_pairs import COLLISION  # noqa: E402

from app.services.avoidance_simulator import _burn_score  # noqa: E402
from app.services.maneuver_planner import apply_impulsive_burn_sgp4  # noqa: E402
from app.services.tca_finder import _sgp4_state_at  # noqa: E402


def test_score_prefers_a_wider_miss_then_a_smaller_burn():
    def score(miss_km, dv_fraction):
        return _burn_score(miss_km, dv_fraction, weight_miss=1.0, weight_dv=0.3)

    assert score(8.0, 0.02) < score(0.4, 0.02) < score(0.001, 0.02)
    assert score(12.0, 0.02) < score(300.0, 1.0)


@pytest.mark.parametrize("hours", [6, 48])
def test_no_burn_changes_nothing(hours):
    _, line1, line2 = IRIDIUM_33
    path = apply_impulsive_burn_sgp4(
        line1, line2, COLLISION - timedelta(hours=hours), np.zeros(3), hours, 300.0
    )
    expected, _ = _sgp4_state_at(Satrec.twoline2rv(line1, line2), COLLISION)
    assert np.linalg.norm(expected - path[-1]["position_km"]) < 0.01
