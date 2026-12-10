"""Rolling-element bearing geometry and characteristic defect frequencies.

A defect on a bearing component produces an impact every time a rolling
element passes it. Those impacts repeat at fixed multiples ("orders") of the
shaft speed that depend only on the bearing geometry:

* FTF  - fundamental train (cage) frequency
* BPFO - ball pass frequency, outer race
* BPFI - ball pass frequency, inner race
* BSF  - ball spin frequency (a ball defect hits both races, so it shows at 2x BSF)
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BearingGeometry:
    name: str
    n_balls: int
    ball_diameter: float  # any length unit, same as pitch_diameter
    pitch_diameter: float
    contact_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.n_balls < 3:
            raise ValueError("a bearing needs at least 3 rolling elements")
        if not 0 < self.ball_diameter < self.pitch_diameter:
            raise ValueError("ball diameter must be positive and smaller than pitch diameter")

    @property
    def _ratio(self) -> float:
        return self.ball_diameter / self.pitch_diameter * math.cos(math.radians(self.contact_angle_deg))

    def defect_orders(self) -> dict[str, float]:
        """Defect frequencies as multiples of the shaft rotation frequency."""
        r = self._ratio
        return {
            "ftf": 0.5 * (1 - r),
            "bpfo": self.n_balls / 2 * (1 - r),
            "bpfi": self.n_balls / 2 * (1 + r),
            "bsf": self.pitch_diameter / (2 * self.ball_diameter) * (1 - r**2),
        }

    def defect_frequencies(self, shaft_hz: float) -> dict[str, float]:
        """Defect frequencies in Hz for a given shaft frequency."""
        return {k: v * shaft_hz for k, v in self.defect_orders().items()}


# Deep-groove ball bearing used on many small induction motors
# (and on the drive end of the well-known CWRU bearing test rig).
SKF_6205 = BearingGeometry("SKF 6205-2RS", n_balls=9, ball_diameter=7.94, pitch_diameter=39.04)

BEARINGS: dict[str, BearingGeometry] = {
    "6205": SKF_6205,
    # SKF 6203-2RS: 8 balls, 6.75 mm balls, 28.5 mm pitch
    "6203": BearingGeometry("SKF 6203-2RS", n_balls=8, ball_diameter=6.75, pitch_diameter=28.5),
    # SKF 6308: 8 balls, 15.08 mm balls, 65.0 mm pitch
    "6308": BearingGeometry("SKF 6308", n_balls=8, ball_diameter=15.08, pitch_diameter=65.0),
}


def get_bearing(name: str) -> BearingGeometry:
    try:
        return BEARINGS[name]
    except KeyError:
        raise ValueError(f"unknown bearing {name!r}; choose from {sorted(BEARINGS)}") from None
