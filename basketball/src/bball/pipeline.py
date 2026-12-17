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
from .annotate import draw_court_lines, draw_hud, draw_player, draw_trail, overlay, shade_outside
from .camera import estimate_trajectory
from .config import DEFAULT_CONFIG, load_config, resolve
from .court import CourtSpec, get_court
from .homography import Calibration, court_mask, court_polygon, foot_points, inside_court, project
from .minimap import Minimap
from .teams import TeamClassifier, floor_color, jersey_feature

UNKNOWN_COLOR = (160, 160, 160)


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
        cache = resolve(cfg["output"]["dir"]) / f".{video.stem}_camera.npy" if cam.get("cache", True) else None
        if cache and cache.exists() and cache.stat().st_mtime < video.stat().st_mtime:
            cache.unlink()
        Hs = estimate_trajectory(video, calib.H, calib.frame_index, cam.get("ignore_rects", []),
                                 min_inliers=cam.get("min_inliers", 120), cache=cache)
        homography_at = lambda i: Hs[min(i, len(Hs) - 1)]
    else:
        homography_at = lambda i: calib.H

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

    # Output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_name(out_path.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    csv_file = open(out_path.with_suffix(".csv"), "w", newline="") if o["export_csv"] else None
    rows = csv.writer(csv_file) if csv_file else None
    if rows:
        rows.writerow(["frame", "time_s", "track_id", "player", "team", "conf",
                       "x1", "y1", "x2", "y2", "foot_px_x", "foot_px_y", f"court_x_{spec.unit}", f"court_y_{spec.unit}"])

    # Per-track state
    display_id: dict[int, int] = {}                       # BoT-SORT id -> compact on-screen number
    smooth: dict[int, np.ndarray] = {}                    # EMA court position
    seen: dict[int, int] = defaultdict(int)               # frames each track has been on court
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
        on_court = inside_court(court, spec, margin)

        if teams and fi % 10 == 0:  # floor colour shifts as the camera moves; refresh it periodically
            floor = floor_color(r.orig_img, court_mask(frame.shape, H_inv, spec))
        if a.get("shade_outside", 0) > 0:
            shade_outside(frame, court_polygon(H_inv, spec), a["shade_outside"])
        if a["draw_court_lines"]:
            draw_court_lines(frame, [np.round(project(H_inv, pl)).astype(np.int32) for pl in court_lines])

        players, trails, counts = [], [], defaultdict(int)
        for box, tid, conf, fpx, cxy in zip(xyxy[on_court], ids[on_court], confs[on_court],
                                            feet[on_court], court[on_court]):
            tid = int(tid)
            seen[tid] += 1
            team = teams.assign(tid, jersey_feature(r.orig_img, box, floor)) if teams else None
            if seen[tid] < a.get("min_track_frames", 1):
                continue
            pid = display_id.setdefault(tid, len(display_id) + 1)
            color = colors[team] if team is not None else UNKNOWN_COLOR
            counts[names[team] if team is not None else "?"] += 1

            smooth[tid] = cxy if tid not in smooth else alpha * smooth[tid] + (1 - alpha) * cxy
            court_hist[tid].append(smooth[tid])
            hist = np.array(court_hist[tid])

            if len(hist) > 1 and a["trail_length"] > 0:
                draw_trail(frame, project(H_inv, hist[-a["trail_length"]:]), color)
            draw_player(frame, box, color, f"#{pid}" if a["show_ids"] else None)
            players.append((smooth[tid], color, str(pid)))
            trails.append((hist[-mm["trail_length"]:], color))

            if rows:
                rows.writerow([fi, round(fi / fps, 3), tid, pid, names[team] if team is not None else "",
                               round(float(conf), 3), *np.round(box, 1), *np.round(fpx, 1), *np.round(smooth[tid], 3)])

        if minimap:
            overlay(frame, minimap.render(players, trails, legend), mm["width_frac"], mm["position"])
        draw_hud(frame, [f"frame {fi}   on court: {len(players)}",
                         "   ".join(f"{k}: {v}" for k, v in sorted(counts.items()))])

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
