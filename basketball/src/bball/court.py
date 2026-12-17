"""Court geometry in real-world units.

Coordinate system (same for every standard):
    origin = far-left corner as seen from the main camera
    x      = along the court length, left baseline -> right baseline  (0 .. length)
    y      = across the court, far sideline -> near sideline          (0 .. width)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CourtSpec:
    name: str
    unit: str
    length: float
    width: float
    lane_width: float           # width of the painted key
    lane_length: float          # baseline to free-throw line
    circle_radius: float        # centre circle and free-throw circle
    hoop_offset: float          # baseline to centre of the rim
    rim_radius: float
    three_radius: float         # rim centre to the three-point arc
    three_corner_offset: float  # sideline to the straight corner three-point line

    @property
    def mid_y(self) -> float:
        return self.width / 2

    def keypoints(self) -> dict[str, tuple[float, float]]:
        """Named landmarks that are easy to click in a video frame."""
        L, W, m = self.length, self.width, self.mid_y
        hw, ll, r = self.lane_width / 2, self.lane_length, self.circle_radius
        return {
            "corner_far_left": (0.0, 0.0),
            "corner_far_right": (L, 0.0),
            "corner_near_right": (L, W),
            "corner_near_left": (0.0, W),
            "midcourt_far": (L / 2, 0.0),
            "midcourt_near": (L / 2, W),
            "center_circle_far": (L / 2, m - r),
            "center_circle_near": (L / 2, m + r),
            "left_lane_baseline_far": (0.0, m - hw),
            "left_lane_baseline_near": (0.0, m + hw),
            "left_free_throw_far": (ll, m - hw),
            "left_free_throw_near": (ll, m + hw),
            "right_lane_baseline_far": (L, m - hw),
            "right_lane_baseline_near": (L, m + hw),
            "right_free_throw_far": (L - ll, m - hw),
            "right_free_throw_near": (L - ll, m + hw),
        }

    def line_features(self) -> dict[str, tuple[float, float, float]]:
        """Straight court lines as (a, b, c) with a*x + b*y + c = 0, for line-based calibration."""
        L, W, m = self.length, self.width, self.mid_y
        hw, ll = self.lane_width / 2, self.lane_length
        return {
            "far_sideline": (0, 1, 0), "near_sideline": (0, 1, -W),
            "left_baseline": (1, 0, 0), "right_baseline": (1, 0, -L),
            "halfcourt": (1, 0, -L / 2),
            "left_lane_far": (0, 1, -(m - hw)), "left_lane_near": (0, 1, -(m + hw)),
            "left_ft_line": (1, 0, -ll),
            "right_lane_far": (0, 1, -(m - hw)), "right_lane_near": (0, 1, -(m + hw)),
            "right_ft_line": (1, 0, -(L - ll)),
        }

    def arc_features(self) -> dict[str, tuple[tuple[float, float], float]]:
        """Circular markings as ((cx, cy), radius). Only click points on the curved part."""
        L, m, h = self.length, self.mid_y, self.hoop_offset
        return {
            "left_three": ((h, m), self.three_radius), "right_three": ((L - h, m), self.three_radius),
            "center_circle": ((L / 2, m), self.circle_radius),
            "left_ft_circle": ((self.lane_length, m), self.circle_radius),
            "right_ft_circle": ((L - self.lane_length, m), self.circle_radius),
        }

    def lines(self, arc_steps: int = 48) -> list[np.ndarray]:
        """Court markings as polylines (each an Nx2 float array in court units)."""
        L, W, m = self.length, self.width, self.mid_y
        hw, ll, r = self.lane_width / 2, self.lane_length, self.circle_radius

        lines = [
            np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)], dtype=float),  # boundary
            np.array([(L / 2, 0), (L / 2, W)], dtype=float),                  # half-court line
            _circle(L / 2, m, r, arc_steps),                                  # centre circle
        ]

        # Build the left half, then mirror it for the right.
        left = [
            np.array([(0, m - hw), (ll, m - hw), (ll, m + hw), (0, m + hw)], dtype=float),  # key
            _circle(ll, m, r, arc_steps),                                                   # free-throw circle
            _circle(self.hoop_offset, m, self.rim_radius, 16),                               # rim
            self._three_point_line(arc_steps),
        ]
        for pl in left:
            lines.append(pl)
            mirrored = pl.copy()
            mirrored[:, 0] = L - mirrored[:, 0]
            lines.append(mirrored)
        return lines

    def _three_point_line(self, steps: int) -> np.ndarray:
        m, R, h, c = self.mid_y, self.three_radius, self.hoop_offset, self.three_corner_offset
        theta0 = math.asin((m - c) / R)  # angle where the arc meets the straight corner lines
        arc = [(h + R * math.cos(t), m + R * math.sin(t)) for t in np.linspace(-theta0, theta0, steps)]
        return np.array([(0.0, c), *arc, (0.0, self.width - c)], dtype=float)


def _circle(cx: float, cy: float, r: float, steps: int) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, steps + 1)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


COURTS: dict[str, CourtSpec] = {
    "fiba": CourtSpec(
        name="fiba", unit="m", length=28.0, width=15.0,
        lane_width=4.9, lane_length=5.8, circle_radius=1.8,
        hoop_offset=1.575, rim_radius=0.225,
        three_radius=6.75, three_corner_offset=0.9,
    ),
    "nba": CourtSpec(
        name="nba", unit="ft", length=94.0, width=50.0,
        lane_width=16.0, lane_length=19.0, circle_radius=6.0,
        hoop_offset=5.25, rim_radius=0.75,
        three_radius=23.75, three_corner_offset=3.0,
    ),
}


def get_court(name: str) -> CourtSpec:
    try:
        return COURTS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown court standard {name!r}; choose from {sorted(COURTS)}") from None
