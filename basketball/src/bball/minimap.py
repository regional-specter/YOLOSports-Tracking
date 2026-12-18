"""Top-down 2D court rendering (the "minimap").

Players are drawn as shaded balls (Lambert + specular lighting, soft drop shadow) and their
paths as bold polylines that fade in from tail to head. Trails may contain NaN rows: those
mark a break (track gap or implausible jump) and nothing is drawn across them.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .court import CourtSpec

FLOOR = (118, 162, 207)       # BGR light wood
APRON = (52, 52, 58)          # surround
LINE = (250, 250, 250)
FONT = cv2.FONT_HERSHEY_SIMPLEX

_LIGHT = np.array([-0.45, -0.55, 0.70])        # from the top-left, towards the viewer
_LIGHT /= np.linalg.norm(_LIGHT)
_HALF = (_LIGHT + np.array([0, 0, 1.0])) / np.linalg.norm(_LIGHT + np.array([0, 0, 1.0]))


def text_color(bgr) -> tuple[int, int, int]:
    b, g, r = bgr
    return (20, 20, 20) if 0.299 * r + 0.587 * g + 0.114 * b > 140 else (245, 245, 245)


@lru_cache(maxsize=64)
def ball_sprite(color: tuple[int, int, int], r: int) -> tuple[np.ndarray, np.ndarray]:
    """(BGR image, alpha 0..1) of a lit sphere of radius r, with an anti-aliased edge."""
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) / r
    d = np.sqrt(xx ** 2 + yy ** 2)
    nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
    normal = np.stack([xx, yy, nz], axis=-1)
    diffuse = np.clip(normal @ _LIGHT, 0, 1)
    specular = np.clip(normal @ _HALF, 0, 1) ** 40
    shade = 0.30 + 0.85 * diffuse
    rim = np.clip((d - 0.82) / 0.18, 0, 1)                      # darken the outer edge a little
    base = np.array(color, np.float32)
    img = base * (shade * (1 - 0.45 * rim))[..., None] + 255 * 0.65 * specular[..., None]
    alpha = np.clip((1 - d) * r + 0.5, 0, 1)                    # ~1px anti-aliased silhouette
    return np.clip(img, 0, 255).astype(np.uint8), alpha.astype(np.float32)


def _blend(img: np.ndarray, sprite: np.ndarray, alpha: np.ndarray, cx: int, cy: int) -> None:
    r = sprite.shape[0] // 2
    h, w = img.shape[:2]
    x0, y0, x1, y1 = cx - r, cy - r, cx + r + 1, cy + r + 1
    sx0, sy0 = max(0, -x0), max(0, -y0)
    sx1, sy1 = sprite.shape[1] - max(0, x1 - w), sprite.shape[0] - max(0, y1 - h)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    roi = img[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
    a = alpha[sy0:sy1, sx0:sx1, None]
    roi[:] = (sprite[sy0:sy1, sx0:sx1] * a + roi * (1 - a)).astype(np.uint8)


class Minimap:
    def __init__(self, spec: CourtSpec, width_px: int = 960, pad_frac: float = 0.05, legend_h: int | None = None):
        self.spec = spec
        self.pad = int(width_px * pad_frac)
        self.scale = (width_px - 2 * self.pad) / spec.length
        self.court_h = int(round(spec.width * self.scale)) + 2 * self.pad
        self.legend_h = legend_h if legend_h is not None else int(width_px * 0.055)
        self.size = (width_px, self.court_h + self.legend_h)   # (w, h)
        self.ball_r = max(7, int(width_px / 46))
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
        lw = max(1, int(round(self.scale * (0.06 if self.spec.unit == "m" else 0.2))))
        for pl in self.spec.lines():
            pts = np.round(self.to_px(pl)).astype(np.int32)
            cv2.polylines(img, [pts], False, LINE, lw, cv2.LINE_AA)
        return img

    def _draw_trail(self, img: np.ndarray, pts: np.ndarray, color) -> None:
        px = self.to_px(pts)
        n = len(px)
        max_t = max(3, int(self.ball_r * 0.75))
        col = np.array(color, np.float32)
        floor = np.array(FLOOR, np.float32)
        for i in range(1, n):
            a, b = px[i - 1], px[i]
            if np.isnan(a).any() or np.isnan(b).any():
                continue
            t = i / (n - 1)                                     # 0 at the tail, 1 at the head
            c = tuple(int(v) for v in floor + (col - floor) * (0.25 + 0.75 * t))
            thick = max(2, int(round(2 + (max_t - 2) * t)))
            cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), c, thick, cv2.LINE_AA)

    def _fill_shapes(self, img: np.ndarray, shapes, alpha: float = 0.32) -> None:
        """Team hulls, translucent fill (drawn under the trails)."""
        if not shapes:
            return
        layer = img.copy()
        for hull, color, _ in shapes:
            cv2.fillPoly(layer, [np.round(self.to_px(hull)).astype(np.int32)], color, cv2.LINE_AA)
        cv2.addWeighted(layer, alpha, img, 1 - alpha, 0, dst=img)

    def _outline_shapes(self, img: np.ndarray, shapes) -> None:
        """Hull outlines + a diamond at each team's centre (drawn over the trails, under the balls)."""
        lw = max(2, self.ball_r // 4)
        for hull, color, centroid in shapes:
            pts = np.round(self.to_px(hull)).astype(np.int32)
            cv2.polylines(img, [pts], True, (30, 30, 34), lw + 2, cv2.LINE_AA)   # dark keyline for contrast
            cv2.polylines(img, [pts], True, color, lw, cv2.LINE_AA)
            cx, cy = np.round(self.to_px(centroid)[0]).astype(int)
            d = max(6, int(self.ball_r * 0.6))
            diamond = np.array([(cx, cy - d), (cx + d, cy), (cx, cy + d), (cx - d, cy)], np.int32)
            cv2.fillPoly(img, [diamond], color, cv2.LINE_AA)
            cv2.polylines(img, [diamond], True, (30, 30, 34), 2, cv2.LINE_AA)

    def render(self, players=(), trails=(), legend=(), shapes=()) -> np.ndarray:
        """
        players: iterable of (court_xy, bgr, label)
        trails:  iterable of (Nx2 court points, possibly with NaN breaks, bgr)
        legend:  iterable of (name, bgr)
        shapes:  iterable of (Kx2 court hull, bgr, centroid_xy) drawn under everything else
        """
        img = self.base.copy()
        r = self.ball_r
        self._fill_shapes(img, shapes)

        for pts, color in trails:
            if len(pts) > 1:
                self._draw_trail(img, np.asarray(pts, dtype=np.float64), color)

        self._outline_shapes(img, shapes)

        # Soft drop shadows, all on one layer, blurred once.
        if players:
            shadow = np.zeros(img.shape[:2], np.float32)
            for xy, _, _ in players:
                cx, cy = self.to_px(xy)[0]
                cv2.ellipse(shadow, (int(cx + 0.30 * r), int(cy + 0.45 * r)), (r, int(r * 0.8)), 0, 0, 360, 1.0, -1)
            k = 2 * (r // 2) + 1
            shadow = cv2.GaussianBlur(shadow, (k, k), 0)[..., None] * 0.45
            img[:] = (img * (1 - shadow)).astype(np.uint8)

        for xy, color, label in players:
            cx, cy = np.round(self.to_px(xy)[0]).astype(int)
            sprite, alpha = ball_sprite(tuple(int(c) for c in color), r)
            _blend(img, sprite, alpha, cx, cy)
            if label:
                fs = r / 26 if len(label) < 2 else (r / 32 if len(label) < 3 else r / 40)
                th = 2 if r >= 14 else 1
                (tw, tht), _ = cv2.getTextSize(label, FONT, fs, th)
                cv2.putText(img, label, (cx - tw // 2, cy + tht // 2), FONT, fs, text_color(color), th, cv2.LINE_AA)

        # Legend: one small ball per team.
        lr = max(5, int(self.legend_h * 0.28))
        fs = self.legend_h / 60
        x = self.pad
        y = self.court_h + self.legend_h // 2
        for name, color in legend:
            sprite, alpha = ball_sprite(tuple(int(c) for c in color), lr)
            _blend(img, sprite, alpha, x + lr, y)
            cv2.putText(img, name, (x + 2 * lr + 8, y + int(lr * 0.6)), FONT, fs, (235, 235, 235), 1, cv2.LINE_AA)
            x += 2 * lr + 30 + cv2.getTextSize(name, FONT, fs, 1)[0][0]
        return img
