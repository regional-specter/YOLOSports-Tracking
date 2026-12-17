"""Calibrate from points lying *on* court lines and arcs (no visible corners needed).

Broadcast frames rarely show 4 clean landmark corners, but they show long stretches of
sideline, half-court line, key edges and three-point arcs. Every image point on a known court
line gives one linear constraint on H (image -> court):

    [a, b, c] . H . [x, y, 1]^T = 0

so we solve a DLT from line points, then refine with Levenberg-Marquardt including arc points
(|H(p) - centre| = radius), which are down-weighted because they sit near the frame edges where
lens distortion is worst.

Observation file (JSON):
    {
      "standard": "fiba",
      "frame_index": 0,
      "lines": {"far_sideline": [[x, y], ...], "halfcourt": [[x, y], ...], ...},
      "arcs":  {"left_three": [[x, y], ...], ...}
    }
Line/arc names: see CourtSpec.line_features() / arc_features().

Usage:
    uv run bball-calibrate-lines --video data/videos/clip.mp4 --obs data/calibration/clip_lines.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from . import PROJECT_ROOT
from .calibrate import draw_projected_lines, read_frame
from .court import CourtSpec, get_court
from .homography import Calibration, project

# Normalise pixels to ~[-1, 1] so the DLT is well conditioned.
def _norm(w: int, h: int) -> np.ndarray:
    return np.array([[2 / w, 0, -1], [0, 2 / h, -1], [0, 0, 1]])


def _residuals(H: np.ndarray, spec: CourtSpec, obs: dict, arc_weight: float) -> np.ndarray:
    lines, arcs = spec.line_features(), spec.arc_features()
    r = []
    for name, pts in obs.get("lines", {}).items():
        a, b, c = lines[name]
        cp = project(H, pts)
        r.extend(a * cp[:, 0] + b * cp[:, 1] + c)
    for name, pts in obs.get("arcs", {}).items():
        (cx, cy), R = arcs[name]
        cp = project(H, pts)
        r.extend(arc_weight * (np.hypot(cp[:, 0] - cx, cp[:, 1] - cy) - R))
    return np.asarray(r)


def fit_lines(spec: CourtSpec, obs: dict, frame_size: tuple[int, int], arc_weight: float = 0.3,
              iters: int = 200) -> tuple[np.ndarray, float]:
    """Return (H image->court, RMS residual in court units)."""
    lines = spec.line_features()
    T = _norm(*frame_size)
    rows = []
    for name, pts in obs.get("lines", {}).items():
        a, b, c = lines[name]
        for x, y in pts:
            v = T @ np.array([x, y, 1.0])
            rows.append(np.concatenate([a * v, b * v, c * v]))
    if len(rows) < 8:
        raise ValueError(f"Need at least 8 line points, got {len(rows)}")
    _, _, Vt = np.linalg.svd(np.array(rows))
    H = Vt[-1].reshape(3, 3) @ T
    p = (H / H[2, 2]).ravel()[:8]

    def res(q):
        return _residuals(np.append(q, 1).reshape(3, 3), spec, obs, arc_weight)

    lam = 1e-3
    for _ in range(iters):
        r = res(p)
        J = np.empty((len(r), 8))
        for j in range(8):
            d = 1e-7 * max(1.0, abs(p[j]))
            dp = np.zeros(8)
            dp[j] = d
            J[:, j] = (res(p + dp) - r) / d
        JtJ = J.T @ J
        step = np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ)), -J.T @ r)
        if (res(p + step) ** 2).sum() < (r ** 2).sum():
            p, lam = p + step, lam * 0.3
        else:
            lam *= 10
    H = np.append(p, 1).reshape(3, 3)
    return H, float(np.sqrt((res(p) ** 2).mean()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--obs", required=True, type=Path, help="observation JSON (see module docstring)")
    ap.add_argument("--out", type=Path, help="default: data/calibration/<video stem>.json")
    ap.add_argument("--arc-weight", type=float, default=0.3)
    args = ap.parse_args(argv)

    obs = json.loads(args.obs.read_text())
    spec = get_court(obs.get("standard", "fiba"))
    frame_index = int(obs.get("frame_index", 0))
    frame = read_frame(args.video, frame_index)
    h, w = frame.shape[:2]

    H, rms = fit_lines(spec, obs, (w, h), args.arc_weight)
    calib = Calibration(spec.name, (w, h), [], np.empty((0, 2)), np.empty((0, 2)), H, frame_index=frame_index)

    out = args.out or PROJECT_ROOT / "data" / "calibration" / f"{args.video.stem}.json"
    calib.save(out, method="lines", rms_residual=round(rms, 4), source_video=str(args.video))
    check = draw_projected_lines(frame, calib, spec)
    for group in ("lines", "arcs"):
        for pts in obs.get(group, {}).values():
            for x, y in pts:
                cv2.circle(check, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(out.with_name(out.stem + "_check.jpg")), check)
    print(f"RMS residual {rms:.3f} {spec.unit}. Saved {out} (+ _check.jpg)")


if __name__ == "__main__":
    main()
