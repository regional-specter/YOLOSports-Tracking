"""Team spacing: the shape each team makes on the court, and how much floor it covers.

For each team we take its players' court positions and compute the convex hull: the
smallest convex polygon containing them all (think of a rubber band around the players).
Its area, in square court units, is the team's spacing.

    offense: bigger is usually better (defenders have more ground to cover)
    defense: smaller is usually better (compact, players close enough to help)

Broadcast cameras don't always show every player, so a player's last known position is
held for `hold_frames`, and a team's shape is only measured when at least `min_players`
of its players are known. Fewer known players would shrink the polygon and understate
spacing, so we report nothing rather than a misleading number.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .minimap import FONT, ball_sprite, _blend

BG = (30, 30, 34)             # panel surface (#221E1E)
INK = (235, 235, 235)         # primary text
MUTED = (150, 150, 156)       # secondary text / axis labels
GRID = (62, 62, 68)           # recessive grid lines


@dataclass
class TeamShape:
    team: int
    hull: np.ndarray          # Kx2 court coordinates, convex hull
    area: float               # square court units (m^2 for FIBA, ft^2 for NBA)
    centroid: np.ndarray      # mean player position
    n_players: int
    display_area: float = 0.0  # lightly smoothed area for on-screen numbers and the chart


def team_shape(team: int, points: np.ndarray) -> TeamShape:
    pts = np.asarray(points, np.float32).reshape(-1, 2)
    hull = cv2.convexHull(pts).reshape(-1, 2)
    return TeamShape(team, hull.astype(np.float64), float(cv2.contourArea(hull)), pts.mean(axis=0), len(pts))


class SpacingTracker:
    def __init__(self, teams: list[int], fps: float, team_size: int = 5, min_players: int = 4,
                 hold_frames: int = 25, history_s: float = 8.0, smoothing: float = 0.7):
        self.teams = list(teams)
        self.team_size, self.min_players, self.hold = team_size, min_players, hold_frames
        self.last: dict[int, tuple[int, np.ndarray, int]] = {}      # track id -> (frame, xy, team)
        n = max(2, int(round(fps * history_s)))
        self.history = {t: deque([np.nan] * n, maxlen=n) for t in self.teams}
        # A player joining/leaving the hull makes the area step for a frame; an EMA on the
        # *displayed* value calms that (raw areas still go to the CSV). Reset after gaps.
        self.alpha = smoothing
        self._ema: dict[int, float | None] = {t: None for t in self.teams}

    def update(self, fi: int, observations) -> dict[int, TeamShape | None]:
        """observations: iterable of (track_id, court_xy, team or None) seen this frame."""
        for tid, xy, team in observations:
            if team in self.teams:
                self.last[tid] = (fi, np.asarray(xy, np.float64), team)
            else:
                self.last.pop(tid, None)            # relabelled (e.g. as referee) or unsure
        self.last = {k: v for k, v in self.last.items() if fi - v[0] <= self.hold}

        shapes: dict[int, TeamShape | None] = {}
        for t in self.teams:
            # Most recently seen first, capped at team size (an ID switch can leave a stale duplicate).
            members = sorted((v for v in self.last.values() if v[2] == t), key=lambda v: -v[0])[:self.team_size]
            shape = team_shape(t, [m[1] for m in members]) if len(members) >= self.min_players else None
            if shape:
                prev = self._ema[t]
                shape.display_area = shape.area if prev is None else self.alpha * prev + (1 - self.alpha) * shape.area
                self._ema[t] = shape.display_area
            else:
                self._ema[t] = None
            shapes[t] = shape
            self.history[t].append(shape.display_area if shape else np.nan)
        return shapes


def _put_area(img, value: float, unit: str, org, scale: float, color, thick: int) -> int:
    """Draw '<value> m²' (Hershey fonts have no ², so the 2 is drawn as a superscript)."""
    x, y = org
    num = f"{value:.0f} {unit}"
    cv2.putText(img, num, (x, y), FONT, scale, color, thick, cv2.LINE_AA)
    (tw, th), _ = cv2.getTextSize(num, FONT, scale, thick)
    cv2.putText(img, "2", (x + tw + 2, y - int(th * 0.55)), FONT, scale * 0.5, color, max(1, thick - 1), cv2.LINE_AA)
    return tw + int(scale * 14)


def _nice_ceiling(v: float, ticks: int = 4) -> float:
    """Smallest ticks * step >= v with a round step, so every gridline gets a round label."""
    for step in (5, 10, 20, 25, 50, 100, 200, 250, 500, 1000):
        if v <= step * ticks:
            return float(step * ticks)
    return float(np.ceil(v / (1000 * ticks)) * 1000 * ticks)


class SpacingPanel:
    """Side panel: per-team spacing now, plus a line chart of the last few seconds."""

    def __init__(self, names: list[str], colors: list[tuple[int, int, int]], unit: str,
                 history_s: float, team_size: int, y_floor: float = 50.0):
        self.names, self.colors, self.unit = names, colors, unit
        self.history_s, self.team_size = history_s, team_size
        self.y_max = y_floor                      # only grows, so the chart never jumps around

    def render(self, w: int, h: int, tracker: SpacingTracker, shapes: dict[int, TeamShape | None]) -> np.ndarray:
        img = np.full((h, w, 3), BG, np.uint8)
        pad = max(12, w // 28)
        s = h / 432                                 # scale text with panel height
        y = pad + int(22 * s)
        cv2.putText(img, "Team spacing", (pad, y), FONT, 0.75 * s, INK, 2, cv2.LINE_AA)
        y += int(22 * s)
        cv2.putText(img, f"floor area covered by each team, square {'metres' if self.unit == 'm' else 'feet'}", (pad, y), FONT, 0.45 * s, MUTED, 1, cv2.LINE_AA)

        # Current values: one row per team. Identity = ball colour + name; numbers in text ink.
        y += int(40 * s)
        r = int(9 * s)
        for t in tracker.teams:
            color = tuple(int(c) for c in self.colors[t])
            sprite, alpha = ball_sprite(color, r)
            _blend(img, sprite, alpha, pad + r, y - int(7 * s))
            cv2.putText(img, self.names[t], (pad + 2 * r + 10, y), FONT, 0.55 * s, INK, 1, cv2.LINE_AA)
            vx = pad + int(w * 0.42)
            shape = shapes.get(t)
            if shape:
                _put_area(img, shape.display_area, self.unit, (vx, y + int(2 * s)), 0.8 * s, INK, 2)
                cv2.putText(img, f"{shape.n_players}/{self.team_size} tracked", (pad + int(w * 0.72), y),
                            FONT, 0.42 * s, MUTED, 1, cv2.LINE_AA)
            else:
                cv2.putText(img, "not enough players in view", (vx, y), FONT, 0.42 * s, MUTED, 1, cv2.LINE_AA)
            y += int(34 * s)

        # Line chart.
        cx0, cx1 = pad + int(40 * s), w - pad - int(84 * s)       # right margin for end labels
        cy0, cy1 = y + int(10 * s), h - pad - int(22 * s)
        series = {t: np.array(tracker.history[t], np.float64) for t in tracker.teams}
        peak = max([np.nanmax(v) for v in series.values() if np.isfinite(v).any()] + [0])
        self.y_max = max(self.y_max, _nice_ceiling(peak * 1.1))

        def to_y(v):
            return cy1 - (cy1 - cy0) * v / self.y_max

        for k in range(5):                                         # recessive grid + y labels
            v = self.y_max * k / 4
            gy = int(round(to_y(v)))
            cv2.line(img, (cx0, gy), (cx1, gy), GRID, 1, cv2.LINE_AA)
            cv2.putText(img, f"{v:.0f}", (pad, gy + 4), FONT, 0.38 * s, MUTED, 1, cv2.LINE_AA)
        cv2.putText(img, f"last {self.history_s:.0f} s", (cx0, h - pad), FONT, 0.38 * s, MUTED, 1, cv2.LINE_AA)
        cv2.putText(img, "now", (cx1 - int(22 * s), h - pad), FONT, 0.38 * s, MUTED, 1, cv2.LINE_AA)

        ends = []
        for t, vals in series.items():
            n = len(vals)
            xs = cx0 + (cx1 - cx0) * np.arange(n) / (n - 1)
            color = tuple(int(c) for c in self.colors[t])
            for i in range(1, n):                                  # NaN = not measured: leave a gap
                if np.isfinite(vals[i - 1]) and np.isfinite(vals[i]):
                    cv2.line(img, (int(xs[i - 1]), int(to_y(vals[i - 1]))), (int(xs[i]), int(to_y(vals[i]))),
                             color, 2, cv2.LINE_AA)
            if np.isfinite(vals[-1]):
                ends.append([to_y(vals[-1]), t])

        # End markers + direct labels; nudge labels apart if the lines end close together.
        ends.sort()
        min_gap = 16 * s
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
        for ly, t in ends:
            color = tuple(int(c) for c in self.colors[t])
            ey = int(to_y(series[t][-1]))
            cv2.circle(img, (cx1, ey), int(5 * s), BG, -1, cv2.LINE_AA)               # 2px surface ring
            cv2.circle(img, (cx1, ey), int(4 * s), color, -1, cv2.LINE_AA)
            cv2.putText(img, self.names[t], (cx1 + int(10 * s), int(ly) + 4), FONT, 0.42 * s, INK, 1, cv2.LINE_AA)
        return img
