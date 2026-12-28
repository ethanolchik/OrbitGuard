from datetime import datetime, timedelta

import numpy as np
import pytest
from sgp4.api import Satrec

from app.services.cowell_propagator import _j2_j6_acceleration
from app.services.maneuver_planner import apply_impulsive_burn_sgp4
from app.services.orbital_constants import GM_EARTH_KM3_S2, J2, J3, J4, R_EARTH_KM, PropagationConfig
from app.services.tca_finder import _sgp4_state_at

LINE1 = "1 24946U 97051C   09040.78448243 +.00000153 +00000-0 +47668-4 0 09994"
LINE2 = "2 24946 086.3994 121.7028 0002288 085.1644 274.9812 14.34219863597336"


def _zonal_potential(position: np.ndarray) -> float:
    r = np.linalg.norm(position)
    s = position[2] / r
    ratio = R_EARTH_KM / r
    legendre = {
        2: (J2, (3 * s**2 - 1) / 2),
        3: (J3, (5 * s**3 - 3 * s) / 2),
        4: (J4, (35 * s**4 - 30 * s**2 + 3) / 8),
    }
    return -GM_EARTH_KM3_S2 / r * sum(j * ratio**n * p for n, (j, p) in legendre.items())


@pytest.mark.parametrize("position", [[4000, 3000, 5000], [7100, 0, 0], [-1000, 2500, -6600]])
def test_harmonics_are_the_gradient_of_the_potential(position):
    position, step = np.array(position, dtype=float), 0.5
    expected = np.array([
        (_zonal_potential(position + axis) - _zonal_potential(position - axis)) / (2 * step)
        for axis in np.eye(3) * step
    ])
    assert np.allclose(_j2_j6_acceleration(position, PropagationConfig()), expected, rtol=0, atol=1e-11)


def test_no_burn_stays_on_the_original_orbit():
    start, hours = datetime(2009, 2, 10, 4, 0), 12
    end = apply_impulsive_burn_sgp4(LINE1, LINE2, start, np.zeros(3), hours, 60)[-1]
    expected, _ = _sgp4_state_at(Satrec.twoline2rv(LINE1, LINE2), start + timedelta(hours=hours))
    assert np.linalg.norm(np.array(end["position_km"]) - expected) < 5.0
