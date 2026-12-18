"""Image <-> court plane mapping with cv2.findHomography."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .court import CourtSpec


@dataclass
class Calibration:
    standard: str
    frame_size: tuple[int, int]                    # (width, height) of the calibrated video
    names: list[str]
    image_points: np.ndarray                       # Nx2 pixels
    court_points: np.ndarray                       # Nx2 court units
    H: np.ndarray = field(default=None)            # image -> court
    reprojection_error_px: float = float("nan")
    inliers: list[bool] = field(default_factory=list)
    frame_index: int = 0                           # frame the calibration was made on

    @property
    def H_inv(self) -> np.ndarray:                 # court -> image
        return np.linalg.inv(self.H)

    @classmethod
    def fit(cls, standard: str, frame_size: tuple[int, int], names: list[str],
            image_points, court_points, ransac_px: float = 6.0) -> "Calibration":
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        crt = np.asarray(court_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4:
            raise ValueError("Need at least 4 point correspondences for a homography")

        # Solve court -> image so the RANSAC threshold is in pixels, then invert.
        method = cv2.RANSAC if len(img) > 4 else 0
        H_c2i, mask = cv2.findHomography(crt, img, method, ransac_px)
        if H_c2i is None:
            raise RuntimeError("findHomography failed: are 3+ of the points collinear?")
        inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(img), bool)

        reproj = cv2.perspectiveTransform(crt.reshape(-1, 1, 2), H_c2i).reshape(-1, 2)
        err = float(np.mean(np.linalg.norm(reproj[inliers] - img[inliers], axis=1)))

        H = np.linalg.inv(H_c2i)
        return cls(standard, tuple(frame_size), list(names), img, crt, H / H[2, 2], err, inliers.tolist())

    def save(self, path: Path, **extra) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "standard": self.standard,
            "frame_size": list(self.frame_size),
            "frame_index": self.frame_index,
            "reprojection_error_px": round(self.reprojection_error_px, 3),
            "points": [
                {"name": n, "image": [round(float(v), 2) for v in i],
                 "court": [float(v) for v in c], "inlier": bool(ok)}
                for n, i, c, ok in zip(self.names, self.image_points, self.court_points, self.inliers)
            ],
            "H_image_to_court": self.H.tolist(),
            **extra,
        }
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        d = json.loads(Path(path).read_text())
        pts = d["points"]
        return cls(
            standard=d["standard"],
            frame_size=tuple(d["frame_size"]),
            names=[p["name"] for p in pts],
            image_points=np.array([p["image"] for p in pts], dtype=np.float64).reshape(-1, 2),
            court_points=np.array([p["court"] for p in pts], dtype=np.float64).reshape(-1, 2),
            H=np.array(d["H_image_to_court"], dtype=np.float64),
            reprojection_error_px=d.get("reprojection_error_px", float("nan")),
            inliers=[p.get("inlier", True) for p in pts],
            frame_index=int(d.get("frame_index", 0)),
        )


def project(H: np.ndarray, pts) -> np.ndarray:
    """Apply a homography to Nx2 points. NaN rows (path breaks) stay NaN."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    out = np.full_like(pts, np.nan)
    ok = ~np.isnan(pts).any(axis=1)
    if ok.any():
        out[ok] = cv2.perspectiveTransform(pts[ok].reshape(-1, 1, 2), H).reshape(-1, 2)
    return out


def foot_points(xyxy: np.ndarray) -> np.ndarray:
    """Bottom-centre of each box: where the player touches the floor."""
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    return np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2, xyxy[:, 3]], axis=1)


def inside_court(court_pts: np.ndarray, spec: CourtSpec, margin: float = 0.0) -> np.ndarray:
    """Boolean mask of court points within the playing area (+ margin)."""
    x, y = court_pts[:, 0], court_pts[:, 1]
    return (x >= -margin) & (x <= spec.length + margin) & (y >= -margin) & (y <= spec.width + margin)


def court_polygon(H_inv: np.ndarray, spec: CourtSpec) -> np.ndarray:
    """The court boundary in image pixels (int32 polygon) for a given court -> image homography."""
    corners = [(0, 0), (spec.length, 0), (spec.length, spec.width), (0, spec.width)]
    return np.round(project(H_inv, corners)).astype(np.int32)


def court_mask(shape: tuple[int, int], H_inv: np.ndarray, spec: CourtSpec) -> np.ndarray:
    """uint8 mask (255 inside the court) of the projected playing area."""
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [court_polygon(H_inv, spec)], 255)
    return mask
