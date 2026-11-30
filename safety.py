"""Safety analytics on top of object detections (no deep-learning imports, so it's easy to test).

Two detectors feed this module:
  * best.pt      — custom YOLO11n fine-tuned on a construction-safety dataset.
                   Classes: earplug, no-earplug, wearpack.
  * yolo11n.pt   — stock COCO model, used for people and vehicles.

Proximity is measured in *person heights* rather than pixels, so the same
threshold works for a close-up photo and a wide CCTV frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import hypot

PERSON_CLASSES = {"person"}
VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "train", "forklift", "excavator", "machinery"}
VIOLATION_CLASSES = {"no-earplug"}
COMPLIANT_CLASSES = {"earplug", "wearpack"}


@dataclass
class Detection:
    label: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    conf: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2, (y1 + y2) / 2

    @property
    def height(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


def edge_gap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Shortest distance between two boxes (0 if they overlap). Fairer than centre-to-centre for big machines."""
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return hypot(dx, dy)


@dataclass
class Breach:
    person: Detection
    vehicle: Detection
    distance_person_heights: float


@dataclass
class SiteAudit:
    people: int = 0
    vehicles: int = 0
    ppe_counts: dict[str, int] = field(default_factory=dict)
    breaches: list[Breach] = field(default_factory=list)

    @property
    def ppe_violations(self) -> int:
        return sum(self.ppe_counts.get(c, 0) for c in VIOLATION_CLASSES)

    @property
    def status(self) -> str:
        if self.breaches:
            return "CRITICAL"
        if self.ppe_violations:
            return "WARNING"
        return "CLEAR"

    def telemetry(self) -> dict:
        """Compact, factual summary handed to the LLM report writer."""
        return {
            "status": self.status,
            "people_detected": self.people,
            "vehicles_detected": self.vehicles,
            "ppe_detections": self.ppe_counts,
            "proximity_breaches": [
                {"vehicle": b.vehicle.label, "gap_in_person_heights": round(b.distance_person_heights, 2)}
                for b in self.breaches
            ],
        }


def audit(scene: list[Detection], ppe: list[Detection], threshold_person_heights: float = 1.0) -> SiteAudit:
    people = [d for d in scene if d.label in PERSON_CLASSES]
    vehicles = [d for d in scene if d.label in VEHICLE_CLASSES]
    result = SiteAudit(people=len(people), vehicles=len(vehicles))
    for d in ppe:
        result.ppe_counts[d.label] = result.ppe_counts.get(d.label, 0) + 1
    for p in people:
        for v in vehicles:
            gap = edge_gap(p.box, v.box) / p.height
            if gap < threshold_person_heights:
                result.breaches.append(Breach(p, v, gap))
    result.breaches.sort(key=lambda b: b.distance_person_heights)
    return result
