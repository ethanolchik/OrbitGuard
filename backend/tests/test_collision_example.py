import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "build_collision_example", ROOT / "scripts" / "build_collision_example.py"
)
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


def test_matches_the_recorded_collision():
    built = example.build()
    # CelesTrak's analysis puts the closest approach at 16:55:59.806 UTC.
    recorded = datetime(2009, 2, 10, 16, 55, 59, 806000)
    predicted = datetime.fromisoformat(built["tca_utc"].replace("Z", ""))
    assert abs((predicted - recorded).total_seconds()) < 0.1
    assert built["miss_distance_km"] < 1.0
    assert built["risk_tier"] == "High"

    middle = len(built["satellites"][0]["frames"]) // 2
    a, b = (np.array(sat["frames"][middle][:3]) for sat in built["satellites"])
    assert abs(np.linalg.norm(a - b) - built["miss_distance_km"]) < 0.01


def test_reroute_clears_the_safety_distance():
    built = example.build()
    reroute = built["reroute"]
    assert reroute["miss_distance_km"] >= 5.0
    assert reroute["risk_tier"] == "Low"
    assert reroute["pc_foster"] < built["pc_foster"]

    # A small burn 12 hours out moves the satellite about 3 * dv * t along its track.
    middle = len(reroute["frames"]) // 2
    before, after = built["satellites"][0]["frames"][middle], reroute["frames"][middle]
    shift = np.linalg.norm(np.array(after[:3]) - np.array(before[:3]))
    expected = 3 * reroute["delta_v_mps"] / 1000 * reroute["burn_lead_hours"] * 3600
    assert abs(shift - expected) / expected < 0.1


def test_published_file_is_current():
    saved, built = json.loads(example.OUTPUT.read_text()), example.build()
    for key in ("tca_utc", "miss_distance_km", "relative_speed_kms", "risk_tier"):
        assert saved[key] == built[key]
    for a, b in zip(saved["satellites"], built["satellites"], strict=True):
        assert np.allclose(a["frames"], b["frames"], atol=1e-3)
    assert np.allclose(saved["reroute"]["frames"], built["reroute"]["frames"], atol=1e-2)
