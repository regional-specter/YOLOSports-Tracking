"""OpenCV drawing helpers for the broadcast-style overlay."""

from __future__ import annotations

import cv2
import numpy as np

from .minimap import text_color

FONT = cv2.FONT_HERSHEY_SIMPLEX


def shade_outside(frame: np.ndarray, court_polygon_px: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """Darken everything outside the projected court polygon; returns the court mask (uint8)."""
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(mask, [court_polygon_px], 255)
    outside = mask == 0
    frame[outside] = (frame[outside] * (1 - strength)).astype(np.uint8)
    return mask


def draw_court_lines(frame: np.ndarray, polylines_px: list[np.ndarray], color=(230, 230, 230), alpha=0.35) -> None:
    layer = frame.copy()
    for pl in polylines_px:
        cv2.polylines(layer, [pl], False, color, 2, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, frame, 1 - alpha, 0, dst=frame)


def draw_trail(frame: np.ndarray, pts: np.ndarray, color, max_thickness: int = 4) -> None:
    """Polyline thickening towards the head. NaN rows are breaks: nothing is drawn across them."""
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    for i in range(1, n):
        a, b = pts[i - 1], pts[i]
        if np.isnan(a).any() or np.isnan(b).any():
            continue
        cv2.line(frame, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)),
                 color, 1 + int(max_thickness * i / n), cv2.LINE_AA)


def draw_player(frame: np.ndarray, box, color, label: str | None = None) -> None:
    """Ellipse under the feet plus a small label tag below it."""
    x1, y1, x2, y2 = (int(v) for v in box)
    cx, w = (x1 + x2) // 2, x2 - x1
    axes = (max(int(w * 0.55), 8), max(int(w * 0.18), 3))
    cv2.ellipse(frame, (cx, y2), axes, 0, -45, 235, color, 2, cv2.LINE_AA)
    if label:
        fs = 0.5
        (tw, th), _ = cv2.getTextSize(label, FONT, fs, 1)
        tx1, ty1 = cx - tw // 2 - 4, y2 + axes[1] + 3
        cv2.rectangle(frame, (tx1, ty1), (tx1 + tw + 8, ty1 + th + 8), color, -1)
        cv2.putText(frame, label, (tx1 + 4, ty1 + th + 3), FONT, fs, text_color(color), 1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, lines: list[str]) -> None:
    y = 28
    for text in lines:
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 1)
        cv2.rectangle(frame, (12, y - th - 6), (24 + tw, y + 6), (25, 25, 25), -1)
        cv2.putText(frame, text, (18, y), FONT, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        y += th + 16


def overlay(frame: np.ndarray, img: np.ndarray, width_frac: float, position: str = "bottom-right",
            margin: int = 16, alpha: float = 0.92) -> None:
    fh, fw = frame.shape[:2]
    w = int(fw * width_frac)
    h = int(img.shape[0] * w / img.shape[1])
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    x = margin if "left" in position else fw - w - margin
    y = margin if "top" in position else fh - h - margin
    roi = frame[y:y + h, x:x + w]
    cv2.addWeighted(img, alpha, roi, 1 - alpha, 0, dst=roi)


def compose_below(frame: np.ndarray, img: np.ndarray, panel_h: int, side=None, bg=(30, 30, 34)) -> np.ndarray:
    """Stack the video frame on top of a panel holding `img` scaled to fit.

    side: optional callable (width, height) -> BGR image. If given, `img` is placed on the left
    and the side image fills the remaining width; otherwise `img` is centred.
    """
    fh, fw = frame.shape[:2]
    pad = max(6, panel_h // 40)
    s = min((panel_h - 2 * pad) / img.shape[0], (fw - 2 * pad) / img.shape[1])
    small = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    panel = np.full((panel_h, fw, 3), bg, np.uint8)
    y = (panel_h - small.shape[0]) // 2
    x = pad if side else (fw - small.shape[1]) // 2
    panel[y:y + small.shape[0], x:x + small.shape[1]] = small
    if side:
        sx = x + small.shape[1] + pad
        side_img = side(fw - sx - pad, panel_h - 2 * pad)
        panel[pad:pad + side_img.shape[0], sx:sx + side_img.shape[1]] = side_img
    return np.vstack([frame, panel])
