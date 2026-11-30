import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from safety import Detection, audit, edge_gap  # noqa: E402


def person(x, y=100, h=100):
    return Detection("person", (x, y, x + 40, y + h))


def test_edge_gap():
    assert edge_gap((0, 0, 10, 10), (5, 5, 20, 20)) == 0  # overlap
    assert edge_gap((0, 0, 10, 10), (13, 14, 20, 20)) == 5  # 3-4-5 triangle


def test_breach_is_scale_invariant():
    # Same scene at 1x and 3x resolution must give the same verdict.
    for s in (1, 3):
        p = Detection("person", (0, 0, 40 * s, 100 * s))
        truck = Detection("truck", (90 * s, 0, 300 * s, 120 * s))  # 50px gap = 0.5 person-heights
        r = audit([p, truck], [], threshold_person_heights=1.0)
        assert r.status == "CRITICAL"
        assert abs(r.breaches[0].distance_person_heights - 0.5) < 1e-9


def test_far_vehicle_is_clear():
    r = audit([person(0), Detection("truck", (500, 100, 700, 200))], [Detection("wearpack", (0, 0, 1, 1))])
    assert r.status == "CLEAR" and r.people == 1 and r.vehicles == 1


def test_ppe_violation_is_warning():
    r = audit([person(0)], [Detection("no-earplug", (0, 0, 5, 5)), Detection("earplug", (0, 0, 5, 5))])
    assert r.status == "WARNING" and r.ppe_violations == 1
    assert r.telemetry()["ppe_detections"] == {"no-earplug": 1, "earplug": 1}
