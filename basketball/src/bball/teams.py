"""Team assignment by clustering jersey colours (unsupervised, no extra model).

Feature per detection: a coarse a/b chroma histogram (+ a 3-bin lightness histogram) of the
torso crop, after dropping pixels that look like the court floor. Using a histogram instead of
a single mean colour copes with jerseys that mix colours (navy with white panels), and removing
floor pixels stops small/side-on players from all drifting toward the floor colour.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np

AB_BINS, AB_RANGE = 6, [[100, 170], [90, 190]]   # OpenCV 8-bit Lab: a, b are offset by 128
L_BINS = 3
FLOOR_DIST = 18.0                                # Lab distance under which a pixel counts as floor


def floor_color(frame: np.ndarray, court_mask: np.ndarray, step: int = 4) -> np.ndarray | None:
    """Median Lab colour of the court area (players are a small fraction of it)."""
    sel = court_mask[::step, ::step] > 0
    if sel.sum() < 100:
        return None
    lab = cv2.cvtColor(frame[::step, ::step], cv2.COLOR_BGR2LAB)[sel]
    return np.median(lab, axis=0).astype(np.float32)


def _torso_pixels(frame: np.ndarray, box) -> np.ndarray | None:
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    crop = frame[max(y1 + int(0.18 * h), 0):max(y1 + int(0.48 * h), 0),
                 max(x1 + int(0.30 * w), 0):max(x2 - int(0.30 * w), 0)]
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return None
    return cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)


def jersey_feature(frame: np.ndarray, box, floor_lab: np.ndarray | None = None):
    """Returns (histogram feature, median Lab colour) for a detection, or None."""
    px = _torso_pixels(frame, box)
    if px is None:
        return None
    if floor_lab is not None:
        keep = np.linalg.norm(px - floor_lab, axis=1) > FLOOR_DIST
        if keep.sum() >= 8:
            px = px[keep]
    ab, _, _ = np.histogram2d(px[:, 1], px[:, 2], bins=AB_BINS, range=AB_RANGE)
    lh, _ = np.histogram(px[:, 0], bins=L_BINS, range=[0, 255])
    hist = np.concatenate([ab.ravel(), 0.5 * lh]) / len(px)
    return hist.astype(np.float32), np.median(px, axis=0)


class TeamClassifier:
    def __init__(self, n_teams: int = 2):
        self.n_teams = n_teams
        self.centers: np.ndarray | None = None       # histogram space, ordered light -> dark
        self.colors_lab: np.ndarray | None = None    # representative jersey colour per cluster
        self.votes: dict[int, Counter] = defaultdict(Counter)

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def fit(self, features) -> None:
        """features: list of (hist, median_lab) tuples from jersey_feature."""
        if len(features) < self.n_teams * 3:
            raise ValueError(f"Only {len(features)} jersey samples; need at least {self.n_teams * 3}")
        X = np.array([f[0] for f in features], np.float32)
        lab = np.array([f[1] for f in features], np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
        _, labels, centers = cv2.kmeans(X, self.n_teams, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        colors = np.array([np.median(lab[labels == k], axis=0) for k in range(self.n_teams)])
        order = np.argsort(-colors[:, 0])            # lightest jersey first: deterministic naming
        self.centers, self.colors_lab = centers[order], colors[order]

    def center_colors_bgr(self) -> list[tuple[int, int, int]]:
        lab = np.clip(self.colors_lab, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        return [tuple(int(v) for v in c[0]) for c in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)]

    def predict(self, feature) -> int:
        return int(np.argmin(np.linalg.norm(self.centers - feature[0], axis=1)))

    def confidence(self, track_id: int) -> tuple[float, int]:
        """(share of votes for the leading team, number of votes) for a track."""
        votes = self.votes.get(track_id)
        if not votes:
            return 0.0, 0
        total = sum(votes.values())
        return votes.most_common(1)[0][1] / total, total

    def assign(self, track_id: int, feature) -> int | None:
        """Accumulate a vote for this track and return its majority team so far."""
        if feature is not None:
            self.votes[track_id][self.predict(feature)] += 1
        votes = self.votes.get(track_id)
        return votes.most_common(1)[0][0] if votes else None
