"""Team assignment by clustering jersey colours (unsupervised, no extra model)."""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np


def jersey_feature(frame: np.ndarray, box) -> np.ndarray | None:
    """Median Lab colour of the torso: central part of the upper half of the box.

    Taking the centre of the torso keeps out most of the floor, arms and skin.
    """
    x1, y1, x2, y2 = (int(v) for v in box)
    w, h = x2 - x1, y2 - y1
    cx1, cx2 = x1 + int(0.30 * w), x2 - int(0.30 * w)
    cy1, cy2 = y1 + int(0.18 * h), y1 + int(0.48 * h)
    crop = frame[max(cy1, 0):max(cy2, 0), max(cx1, 0):max(cx2, 0)]
    if crop.size == 0 or crop.shape[0] < 3 or crop.shape[1] < 3:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0).astype(np.float32)


class TeamClassifier:
    def __init__(self, n_teams: int = 2):
        self.n_teams = n_teams
        self.centers: np.ndarray | None = None      # Lab, ordered light -> dark
        self.votes: dict[int, Counter] = defaultdict(Counter)

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    def fit(self, features: np.ndarray) -> None:
        feats = np.asarray(features, dtype=np.float32).reshape(-1, 3)
        if len(feats) < self.n_teams * 3:
            raise ValueError(f"Only {len(feats)} jersey samples; need at least {self.n_teams * 3}")
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.5)
        _, _, centers = cv2.kmeans(feats, self.n_teams, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
        # Deterministic order: lightest jersey (highest L) first.
        self.centers = centers[np.argsort(-centers[:, 0])]

    def center_colors_bgr(self) -> list[tuple[int, int, int]]:
        lab = np.clip(self.centers, 0, 255).astype(np.uint8).reshape(-1, 1, 3)
        return [tuple(int(v) for v in c[0]) for c in cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)]

    def predict(self, feature: np.ndarray) -> int:
        return int(np.argmin(np.linalg.norm(self.centers - feature, axis=1)))

    def assign(self, track_id: int, feature: np.ndarray | None) -> int | None:
        """Accumulate a vote for this track and return its majority team so far."""
        if feature is not None:
            self.votes[track_id][self.predict(feature)] += 1
        votes = self.votes.get(track_id)
        return votes.most_common(1)[0][0] if votes else None
