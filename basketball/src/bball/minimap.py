"""Top-down 2D court rendering (the "minimap")."""

from __future__ import annotations

import cv2
import numpy as np

from .court import CourtSpec

FLOOR = (118, 162, 207)       # BGR light wood
APRON = (52, 52, 58)          # surround
LINE = (250, 250, 250)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text_color(bgr) -> tuple[int, int, int]:
    b, g, r = bgr
    return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (245, 245, 245)


class Minimap:
    def __init__(self, spec: CourtSpec, width_px: int = 640, pad_frac: float = 0.05, legend_h: int = 34):
        self.spec = spec
        self.pad = int(width_px * pad_frac)
        self.scale = (width_px - 2 * self.pad) / spec.length
        self.court_h = int(round(spec.width * self.scale)) + 2 * self.pad
        self.size = (width_px, self.court_h + legend_h)   # (w, h)
        self.base = self._render_base()

    def to_px(self, court_pts) -> np.ndarray:
        pts = np.asarray(court_pts, dtype=np.float64).reshape(-1, 2)
        return pts * self.scale + self.pad

    def _render_base(self) -> np.ndarray:
        w, h = self.size
        img = np.full((h, w, 3), APRON, np.uint8)
        x0, y0 = self.to_px([(0, 0)])[0].astype(int)
        x1, y1 = self.to_px([(self.spec.length, self.spec.width)])[0].astype(int)
        cv2.rectangle(img, (x0, y0), (x1, y1), FLOOR, -1)
        lw = max(1, int(round(self.scale * (0.05 if self.spec.unit == "m" else 0.17))))
        for pl in self.spec.lines():
            pts = np.round(self.to_px(pl)).astype(np.int32)
            cv2.polylines(img, [pts], False, LINE, lw, cv2.LINE_AA)
        return img

    def render(self, players=(), trails=(), legend=()) -> np.ndarray:
        """
        players: iterable of (court_xy, bgr, label)
        trails:  iterable of (Nx2 court points, bgr)
        legend:  iterable of (name, bgr)
        """
        img = self.base.copy()
        r = max(5, int(self.size[0] / 70))

        for pts, color in trails:
            px = np.round(self.to_px(pts)).astype(np.int32)
            n = len(px)
            for i in range(1, n):
                t = i / n
                c = tuple(int(v * (0.35 + 0.65 * t) + FLOOR[k] * (0.65 - 0.65 * t)) for k, v in enumerate(color))
                cv2.line(img, tuple(px[i - 1]), tuple(px[i]), c, 1 + int(2 * t), cv2.LINE_AA)

        for xy, color, label in players:
            cx, cy = np.round(self.to_px(xy)[0]).astype(int)
            cv2.circle(img, (cx, cy), r + 1, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
            if label:
                fs = r / 16
                (tw, th), _ = cv2.getTextSize(label, FONT, fs, 1)
                cv2.putText(img, label, (cx - tw // 2, cy + th // 2), FONT, fs, text_color(color), 1, cv2.LINE_AA)

        x = self.pad
        y = self.court_h + (self.size[1] - self.court_h) // 2
        for name, color in legend:
            cv2.circle(img, (x + 7, y), 7, (20, 20, 20), -1, cv2.LINE_AA)
            cv2.circle(img, (x + 7, y), 6, color, -1, cv2.LINE_AA)
            cv2.putText(img, name, (x + 20, y + 5), FONT, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
            x += 40 + cv2.getTextSize(name, FONT, 0.5, 1)[0][0]
        return img
