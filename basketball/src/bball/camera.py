"""Camera motion for panning / zooming (broadcast) footage.

A broadcast camera mostly rotates and zooms about a fixed point, so any two frames are
related by a homography of the *whole* image, background included. Given the image->court
homography H_k of one calibrated frame k, every other frame t gets

    H_t = H_key @ M_{t->key}

where M_{t->key} maps frame-t pixels to keyframe pixels, estimated by SIFT matching + RANSAC.
Matching against a keyframe (instead of chaining frame-to-frame) keeps drift low: error only
accumulates when the view has changed so much that a new keyframe is needed.

Players move independently of the camera, but they're a minority of the matched features and
RANSAC rejects them. Static on-screen graphics (scoreboard, bugs) don't move with the scene and
must be masked out via `ignore_rects`.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def static_mask(shape: tuple[int, int], ignore_rects) -> np.ndarray:
    """uint8 mask (255 = usable) with ignore_rects given as [x1, y1, x2, y2] fractions of the frame."""
    h, w = shape
    mask = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in ignore_rects or ():
        mask[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)] = 0
    return mask


class _Matcher:
    def __init__(self, n_features: int = 3000, ratio: float = 0.75):
        self.sift = cv2.SIFT_create(nfeatures=n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self.ratio = ratio

    def features(self, gray: np.ndarray, mask: np.ndarray):
        kp, des = self.sift.detectAndCompute(gray, mask)
        return np.float32([k.pt for k in kp]), des

    def homography(self, a, b) -> tuple[np.ndarray | None, int]:
        """Homography mapping points of features `a` onto features `b`, and its inlier count."""
        (pa, da), (pb, db) = a, b
        if da is None or db is None or len(da) < 8 or len(db) < 8:
            return None, 0
        pairs = self.bf.knnMatch(da, db, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < self.ratio * n.distance]
        if len(good) < 15:
            return None, 0
        src = pa[[m.queryIdx for m in good]]
        dst = pb[[m.trainIdx for m in good]]
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
        return (M, int(inl.sum())) if M is not None else (None, 0)


def estimate_trajectory(video: Path, H_ref: np.ndarray, ref_index: int = 0, ignore_rects=(),
                        scale: float = 0.5, min_inliers: int = 120,
                        cache: Path | None = None) -> list[np.ndarray]:
    """Per-frame image->court homographies for a moving camera.

    Works at `scale` resolution for speed (results are in full-resolution pixels).
    Propagates forward and backward from the calibrated frame `ref_index`.

    Internally this computes R_t, the homography taking frame-t pixels to reference-frame
    pixels, so that H_t = H_ref @ R_t. Only R_t is cached (with the settings it depends on),
    so re-calibrating H_ref never reuses a stale result.
    """
    settings = np.array([ref_index, scale, min_inliers, *np.ravel(ignore_rects or [])], dtype=np.float64)
    R = _load_cache(cache, settings) if cache else None
    if R is None:
        R = _relative_motion(video, ref_index, ignore_rects, scale, min_inliers)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, R=R, settings=settings)
    Hs = [H_ref @ r for r in R]
    return [H / H[2, 2] for H in Hs]


def _load_cache(cache: Path, settings: np.ndarray) -> np.ndarray | None:
    if not cache.exists():
        return None
    try:
        d = np.load(cache)
        if d["settings"].shape == settings.shape and np.allclose(d["settings"], settings):
            return d["R"]
    except (OSError, KeyError, ValueError):
        pass
    return None


def _relative_motion(video: Path, ref_index: int, ignore_rects, scale: float, min_inliers: int) -> np.ndarray:
    """R_t for every frame: homography from frame-t pixels to reference-frame pixels."""

    cap = cv2.VideoCapture(str(video))
    grays = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        grays.append(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not grays:
        raise RuntimeError(f"Could not read frames from {video}")

    mask = static_mask(grays[0].shape, ignore_rects)
    S = np.diag([scale, scale, 1.0])
    S_inv = np.linalg.inv(S)
    matcher = _Matcher()
    Hs: list[np.ndarray | None] = [None] * len(grays)
    Hs[ref_index] = np.eye(3)
    stats = {"keyframes": 1, "lost": 0}

    def propagate(order: list[int]) -> None:
        key_i = order[0]
        key_f = matcher.features(grays[key_i], mask)
        prev_i, prev_f = key_i, key_f
        for t in order[1:]:
            cur_f = matcher.features(grays[t], mask)
            M, n = matcher.homography(cur_f, key_f)
            if n < min_inliers and prev_i != key_i:
                # View has moved on: promote the previous frame to keyframe and retry.
                key_i, key_f = prev_i, prev_f
                stats["keyframes"] += 1
                M, n = matcher.homography(cur_f, key_f)
            if M is None:
                stats["lost"] += 1
                Hs[t] = Hs[prev_i]
            else:
                H = Hs[key_i] @ (S_inv @ M @ S)
                Hs[t] = H / H[2, 2]
            prev_i, prev_f = t, cur_f

    propagate(list(range(ref_index, len(grays))))
    stats["keyframes"] += 1
    propagate(list(range(ref_index, -1, -1)))
    print(f"camera motion: {len(grays)} frames, {stats['keyframes']} keyframes, {stats['lost']} lost")
    return np.array(Hs)
