"""Detect -> track (BoT-SORT) -> court filter -> team labels -> annotate -> mp4.

Usage:
    uv run bball-track --video data/videos/game.mp4
    uv run bball-track --video data/videos/game.mp4 --max-frames 300 --show
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from . import PROJECT_ROOT
from .annotate import compose_below, draw_court_lines, draw_hud, draw_player, draw_trail, overlay, shade_outside
from .camera import estimate_trajectory
from .config import DEFAULT_CONFIG, load_config, resolve
from .court import CourtSpec, get_court
from .homography import Calibration, court_mask, court_polygon, foot_points, inside_court, project
from .minimap import Minimap
from .spacing import SpacingPanel, SpacingTracker
from .teams import TeamClassifier, floor_color, jersey_feature

UNKNOWN_COLOR = (235, 235, 235)   # white: no team vote yet
M_TO_UNIT = {"m": 1.0, "ft": 3.28084}
BREAK = np.array([np.nan, np.nan])      # marks a break in a stored path


def feet_hidden(xyxy: np.ndarray, rects_px: np.ndarray, tol: float = 4.0) -> np.ndarray:
    """True where a box's bottom edge sits on or inside an occluder (scoreboard etc.), i.e. the
    box was cut off by the overlay and its bottom is not where the player's feet are."""
    hidden = np.zeros(len(xyxy), bool)
    for x1, y1, x2, y2 in rects_px:
        cx = (xyxy[:, 0] + xyxy[:, 2]) / 2
        hidden |= (cx >= x1) & (cx <= x2) & (xyxy[:, 3] >= y1 - tol) & (xyxy[:, 3] <= y2)
    return hidden


def camera_shift(H_prev: np.ndarray, H_cur: np.ndarray, w: int, h: int) -> float:
    """Pixels the image centre moved between two frames (0 for a static camera)."""
    c = np.array([[w / 2, h / 2]])
    return float(np.linalg.norm(project(np.linalg.inv(H_cur) @ H_prev, c) - c))


def fit_teams(model: YOLO, video: Path, homography_at, spec: CourtSpec, cfg: dict) -> TeamClassifier:
    """Learn jersey colours from detections on frames sampled across the whole video."""
    m, t = cfg["model"], cfg["teams"]
    cap = cv2.VideoCapture(str(video))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    feats = []
    for idx in np.linspace(0, max(n_frames - 1, 0), t["sample_frames"]).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        r = model.predict(frame, classes=m["classes"], conf=max(m["conf"], 0.4), imgsz=m["imgsz"],
                          device=m["device"], verbose=False)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        H = homography_at(int(idx))
        keep = inside_court(project(H, foot_points(xyxy)), spec, cfg["court"]["margin"])
        floor = floor_color(frame, court_mask(frame.shape, np.linalg.inv(H), spec))
        for box in xyxy[keep]:
            f = jersey_feature(frame, box, floor)
            if f is not None:
                feats.append(f)
    cap.release()

    clf = TeamClassifier(t["n_clusters"])
    clf.fit(feats)
    print(f"Team colours learned from {len(feats)} player crops: {clf.center_colors_bgr()} (BGR, light -> dark)")
    return clf


def to_h264(src: Path, dst: Path) -> bool:
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found; keeping the OpenCV mp4v file.")
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
           "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def run(video: Path, calib: Calibration, cfg: dict, out_path: Path,
        max_frames: int | None = None, show: bool = False) -> None:
    spec = get_court(calib.standard)
    m, a, mm, o = cfg["model"], cfg["annotate"], cfg["minimap"], cfg["output"]
    margin = cfg["court"]["margin"]

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if tuple(calib.frame_size) != (w, h):
        print(f"WARNING: calibration was made at {calib.frame_size}, video is {(w, h)}. Re-calibrate.")

    # Image -> court homography for each frame. Static camera: one for all frames.
    # Moving (broadcast) camera: propagated from the calibrated frame by keyframe matching.
    cam = cfg.get("camera", {})
    if cam.get("mode", "static") == "moving":
        cache = resolve(cfg["output"]["dir"]) / f".{video.stem}_camera.npz" if cam.get("cache", True) else None
        if cache and cache.exists() and cache.stat().st_mtime < video.stat().st_mtime:
            cache.unlink()
        Hs = estimate_trajectory(video, calib.H, calib.frame_index, cam.get("ignore_rects", []),
                                 min_inliers=cam.get("min_inliers", 120), cache=cache)
        homography_at = lambda i: Hs[min(i, len(Hs) - 1)]
        shifts = [0.0] + [camera_shift(Hs[i - 1], Hs[i], w, h) for i in range(1, len(Hs))]
        shift_at = lambda i: shifts[min(i, len(shifts) - 1)]
    else:
        homography_at = lambda i: calib.H
        shift_at = lambda i: 0.0

    # Overlays that hide players' feet (default: the same rects ignored for camera motion).
    occ = cfg["court"].get("occluders")
    occ = cam.get("ignore_rects", []) if occ is None else occ
    occluders_px = np.array([[x1 * w, y1 * h, x2 * w, y2 * h] for x1, y1, x2, y2 in occ]).reshape(-1, 4)

    # Paths: break on gaps or on jumps faster than a person can run (ID switch / bad foot point).
    mo = cfg.get("motion", {})
    max_gap = mo.get("max_gap_frames", 5)
    max_step = mo.get("max_speed_mps", 11.0) * M_TO_UNIT[spec.unit] / fps
    jump_tol = mo.get("jump_tolerance_m", 1.5) * M_TO_UNIT[spec.unit]
    tq = cfg["teams"]

    model = YOLO(str(resolve(m["weights"])))

    # Teams
    teams = fit_teams(model, video, homography_at, spec, cfg) if cfg["teams"]["enabled"] else None
    names = cfg["teams"]["names"]
    if teams:
        colors = [tuple(c) for c in cfg["teams"]["colors"]] if cfg["teams"]["colors"] else teams.center_colors_bgr()
        names = (names + [f"Team {i + 1}" for i in range(len(names), teams.n_teams)])[:teams.n_teams]
        legend = list(zip(names, colors))
    else:
        colors, legend = [], []

    court_lines = spec.lines()
    floor = None
    minimap = Minimap(spec, width_px=mm["width_px"]) if mm["enabled"] else None
    below = minimap is not None and mm["position"] == "below"

    # Team spacing (needs team labels). Referees etc. are excluded via spacing.teams.
    sp = cfg.get("spacing", {})
    spacing = panel = None
    if teams and sp.get("enabled", False):
        wanted = sp.get("teams") or names
        team_idx = [names.index(n) for n in wanted if n in names]
        spacing = SpacingTracker(team_idx, fps, sp.get("team_size", 5), sp.get("min_players", 4),
                                 sp.get("hold_frames", 25), sp.get("history_s", 8), sp.get("smoothing", 0.7))
        panel = SpacingPanel(names, colors, spec.unit, sp.get("history_s", 8), sp.get("team_size", 5))
    out_size = (w, h + int(h * mm.get("below_height_frac", 0.6))) if below else (w, h)

    # Output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_name(out_path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, out_size)
    csv_file = open(out_path.with_suffix(".csv"), "w", newline="") if o["export_csv"] else None
    rows = csv.writer(csv_file) if csv_file else None
    if rows:
        rows.writerow(["frame", "time_s", "track_id", "player", "team", "conf",
                       "x1", "y1", "x2", "y2", "foot_px_x", "foot_px_y", f"court_x_{spec.unit}", f"court_y_{spec.unit}"])
    sp_file = open(out_path.with_name(out_path.stem + "_team_spacing.csv"), "w", newline="") if spacing and o["export_csv"] else None
    sp_rows = csv.writer(sp_file) if sp_file else None
    if sp_rows:
        sp_rows.writerow(["frame", "time_s", "team", "players", f"area_{spec.unit}2",
                          f"centroid_x_{spec.unit}", f"centroid_y_{spec.unit}"])

    def settled_team(tid: int, team: int | None) -> int | None:
        """The track's team only if its votes clearly agree; spacing ignores unsure labels."""
        share, n = teams.confidence(tid)
        ok = n >= sp.get("min_votes", 3) and share >= sp.get("min_label_confidence", 0.6)
        return team if ok else None

    # Per-track state
    display_id: dict[int, int] = {}                       # BoT-SORT id -> compact on-screen number
    smooth: dict[int, np.ndarray] = {}                    # EMA court position
    seen: dict[int, int] = defaultdict(int)               # frames each track has been on court
    last_fi: dict[int, int] = {}                          # last frame each track had a position update
    # Trails are kept in court coordinates so they stay on the floor when the camera moves.
    court_hist = defaultdict(lambda: deque(maxlen=max(mm["trail_length"], a["trail_length"])))
    alpha = mm["smoothing"]

    stream = model.track(
        source=str(video), stream=True, persist=True, tracker=str(resolve(cfg["tracker"]["config"])),
        classes=m["classes"], conf=m["conf"], iou=m["iou"], imgsz=m["imgsz"], device=m["device"], verbose=False,
    )

    t0 = time.time()
    n_done = 0
    for fi, r in enumerate(stream):
        if max_frames and fi >= max_frames:
            break
        frame = r.orig_img.copy()
        boxes = r.boxes
        if boxes.id is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            ids = boxes.id.int().cpu().numpy()
            confs = boxes.conf.cpu().numpy()
        else:
            xyxy, ids, confs = np.empty((0, 4)), np.empty(0, int), np.empty(0)

        H = homography_at(fi)
        H_inv = np.linalg.inv(H)
        feet = foot_points(xyxy)
        court = project(H, feet)
        hidden = feet_hidden(xyxy, occluders_px)
        on_court = inside_court(court, spec, margin) & ~hidden
        # Teams vote only on sharp, reasonably large crops.
        vote_ok = shift_at(fi) <= tq.get("max_camera_shift_px", 1e9)

        if teams and fi % 10 == 0:  # floor colour shifts as the camera moves; refresh it periodically
            floor = floor_color(r.orig_img, court_mask(frame.shape, H_inv, spec))
        if a.get("shade_outside", 0) > 0:
            shade_outside(frame, court_polygon(H_inv, spec), a["shade_outside"])
        if a["draw_court_lines"]:
            draw_court_lines(frame, [np.round(project(H_inv, pl)).astype(np.int32) for pl in court_lines])

        players, trails, counts = [], [], defaultdict(int)
        observed = []                                   # (track id, court xy, settled team) for spacing

        # Feet hidden by an overlay: hold the player's last known court position.
        for tid in ids[hidden]:
            tid = int(tid)
            if tid in display_id and fi - last_fi.get(tid, -10**9) <= max_gap:
                team = teams.assign(tid, None) if teams else None
                color = colors[team] if team is not None else UNKNOWN_COLOR
                counts[names[team] if team is not None else "?"] += 1
                players.append((smooth[tid], color, str(display_id[tid])))
                trails.append((np.array(court_hist[tid])[-mm["trail_length"]:], color))
                if spacing:
                    observed.append((tid, smooth[tid], settled_team(tid, team)))

        for box, tid, conf, fpx, cxy in zip(xyxy[on_court], ids[on_court], confs[on_court],
                                            feet[on_court], court[on_court]):
            tid = int(tid)
            seen[tid] += 1
            big_enough = (box[3] - box[1]) >= tq.get("min_box_height", 0)
            # Skip blurry/tiny crops, unless the track has no vote at all yet (any label beats none).
            first_vote = teams is not None and tid not in teams.votes
            feat = jersey_feature(r.orig_img, box, floor) if teams and ((vote_ok and big_enough) or first_vote) else None
            team = teams.assign(tid, feat) if teams else None
            if seen[tid] < a.get("min_track_frames", 1):
                continue
            pid = display_id.setdefault(tid, len(display_id) + 1)
            color = colors[team] if team is not None else UNKNOWN_COLOR
            counts[names[team] if team is not None else "?"] += 1

            gap = fi - last_fi.get(tid, -10**9)
            if tid not in smooth or gap > max_gap or np.linalg.norm(cxy - smooth[tid]) > jump_tol + max_step * gap:
                if tid in smooth:
                    court_hist[tid].append(BREAK)      # don't draw a line across the gap / jump
                smooth[tid] = cxy
            else:
                smooth[tid] = alpha * smooth[tid] + (1 - alpha) * cxy
            last_fi[tid] = fi
            court_hist[tid].append(smooth[tid])
            hist = np.array(court_hist[tid])

            if len(hist) > 1 and a["trail_length"] > 0:
                draw_trail(frame, project(H_inv, hist[-a["trail_length"]:]), color)
            draw_player(frame, box, color, f"#{pid}" if a["show_ids"] else None)
            players.append((smooth[tid], color, str(pid)))
            trails.append((hist[-mm["trail_length"]:], color))
            if spacing:
                observed.append((tid, smooth[tid], settled_team(tid, team)))

            if rows:
                rows.writerow([fi, round(fi / fps, 3), tid, pid, names[team] if team is not None else "",
                               round(float(conf), 3), *np.round(box, 1), *np.round(fpx, 1), *np.round(smooth[tid], 3)])

        draw_hud(frame, [f"frame {fi}   on court: {len(players)}",
                         "   ".join(f"{k}: {v}" for k, v in sorted(counts.items()))])
        shapes = spacing.update(fi, observed) if spacing else {}
        if sp_rows:
            for t, shp in shapes.items():
                if shp:
                    sp_rows.writerow([fi, round(fi / fps, 3), names[t], shp.n_players, round(shp.area, 2),
                                      *np.round(shp.centroid, 3)])
        hulls = [(shp.hull, colors[t], shp.centroid) for t, shp in shapes.items() if shp]

        if minimap:
            mimg = minimap.render(players, trails, legend, hulls)
            side = (lambda pw, ph: panel.render(pw, ph, spacing, shapes)) if panel else None
            if below:
                frame = compose_below(frame, mimg, out_size[1] - h, side)
            else:
                overlay(frame, mimg, mm["width_frac"], mm["position"])
                if panel:
                    overlay(frame, panel.render(420, 300, spacing, shapes), 0.3, "top-right")

        writer.write(frame)
        n_done += 1
        if show:
            cv2.imshow("bball", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        if fi % 50 == 0:
            print(f"frame {fi}/{total}  {n_done / (time.time() - t0):.1f} fps", flush=True)

    writer.release()
    if csv_file:
        csv_file.close()
    if sp_file:
        sp_file.close()
    if show:
        cv2.destroyAllWindows()

    if o["h264"] and to_h264(raw_path, out_path):
        raw_path.unlink()
    else:
        raw_path.replace(out_path)
    print(f"Done: {n_done} frames in {time.time() - t0:.0f}s -> {out_path}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--calib", type=Path, help="default: data/calibration/<video stem>.json")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, help="default: <output.dir>/<video stem>_tracked.mp4")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--show", action="store_true", help="live preview window (q to stop)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    calib_path = args.calib or PROJECT_ROOT / "data" / "calibration" / f"{args.video.stem}.json"
    if not calib_path.exists():
        sys.exit(f"No calibration at {calib_path}. Run: uv run bball-calibrate --video {args.video}")
    out = args.out or resolve(cfg["output"]["dir"]) / f"{args.video.stem}_tracked.mp4"
    run(args.video, Calibration.load(calib_path), cfg, out, args.max_frames, args.show)


if __name__ == "__main__":
    main()
