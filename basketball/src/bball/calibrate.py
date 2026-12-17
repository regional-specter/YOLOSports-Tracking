"""Interactive court calibration: click court landmarks on a frame -> homography JSON.

Usage:
    uv run bball-calibrate --video data/videos/game.mp4 --standard fiba

Controls (in the "frame" window):
    left-click   place the highlighted landmark, then move to the next one
    n / p        next / previous landmark (skip ones that aren't visible)
    d            delete the point for the highlighted landmark
    enter        fit the homography and preview it (needs 4+ points; 6+ is better)
    y            (in preview) save        any other key: back to editing
    q / esc      quit without saving
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import PROJECT_ROOT
from .court import COURTS, get_court
from .homography import Calibration, project
from .minimap import FONT, Minimap

WIN, REF = "frame", "court reference"


def read_frame(video: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"Could not read frame {index} from {video}")
    return frame


def draw_projected_lines(frame: np.ndarray, calib: Calibration, spec) -> np.ndarray:
    out = frame.copy()
    for pl in spec.lines():
        px = np.round(project(calib.H_inv, pl)).astype(np.int32)
        cv2.polylines(out, [px], False, (0, 255, 255), 2, cv2.LINE_AA)
    for (x, y), ok in zip(calib.image_points, calib.inliers):
        cv2.circle(out, (int(x), int(y)), 6, (0, 200, 0) if ok else (0, 0, 255), -1, cv2.LINE_AA)
    return out


def banner(img: np.ndarray, text: str) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 2)
    cv2.rectangle(img, (0, 0), (tw + 24, th + 20), (20, 20, 20), -1)
    cv2.putText(img, text, (12, th + 10), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--frame", type=int, default=0, help="frame index to calibrate on")
    ap.add_argument("--standard", default="fiba", choices=sorted(COURTS))
    ap.add_argument("--out", type=Path, help="default: data/calibration/<video stem>.json")
    args = ap.parse_args(argv)

    out = args.out or PROJECT_ROOT / "data" / "calibration" / f"{args.video.stem}.json"
    spec = get_court(args.standard)
    keypoints = spec.keypoints()
    names = list(keypoints)
    frame = read_frame(args.video, args.frame)
    h, w = frame.shape[:2]

    ref = Minimap(spec, width_px=620)
    picked: dict[str, tuple[int, int]] = {}
    state = {"idx": 0}

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            picked[names[state["idx"]]] = (x, y)
            state["idx"] = min(state["idx"] + 1, len(names) - 1)

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, min(w, 1400), int(min(w, 1400) * h / w))
    cv2.namedWindow(REF, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        current = names[state["idx"]]

        disp = frame.copy()
        for name, (x, y) in picked.items():
            col = (0, 0, 255) if name == current else (0, 220, 0)
            cv2.circle(disp, (x, y), 6, col, -1, cv2.LINE_AA)
            cv2.putText(disp, name, (x + 8, y - 8), FONT, 0.5, col, 1, cv2.LINE_AA)
        banner(disp, f"click: {current}   [n/p] next/prev  [d] delete  [enter] fit  ({len(picked)} pts)")

        rimg = ref.render()
        for name, xy in keypoints.items():
            cx, cy = np.round(ref.to_px(xy)[0]).astype(int)
            if name == current:
                cv2.circle(rimg, (cx, cy), 11, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(rimg, (cx, cy), 5, (0, 200, 0) if name in picked else (90, 90, 90), -1, cv2.LINE_AA)
        cv2.putText(rimg, current, (ref.pad, ref.size[1] - 12), FONT, 0.55, (0, 0, 255), 1, cv2.LINE_AA)

        cv2.imshow(WIN, disp)
        cv2.imshow(REF, rimg)
        key = cv2.waitKey(20) & 0xFF

        if key in (ord("q"), 27):
            print("Quit without saving.")
            break
        elif key == ord("n"):
            state["idx"] = (state["idx"] + 1) % len(names)
        elif key == ord("p"):
            state["idx"] = (state["idx"] - 1) % len(names)
        elif key == ord("d"):
            picked.pop(current, None)
        elif key in (13, 10):
            if len(picked) < 4:
                print(f"Need at least 4 points, have {len(picked)}.")
                continue
            sel = list(picked)
            try:
                calib = Calibration.fit(args.standard, (w, h), sel,
                                        [picked[n] for n in sel], [keypoints[n] for n in sel])
            except (ValueError, RuntimeError) as e:
                print(e)
                continue
            preview = draw_projected_lines(frame, calib, spec)
            banner(preview, f"mean reprojection error {calib.reprojection_error_px:.1f}px   [y] save   [any] keep editing")
            cv2.imshow(WIN, preview)
            outliers = [n for n, ok in zip(sel, calib.inliers) if not ok]
            print(f"Reprojection error: {calib.reprojection_error_px:.2f}px"
                  + (f"  outliers (red): {outliers}" if outliers else ""))
            if cv2.waitKey(0) & 0xFF == ord("y"):
                calib.frame_index = args.frame
                calib.save(out, method="points", source_video=str(args.video))
                cv2.imwrite(str(out.with_name(out.stem + "_check.jpg")), preview)
                print(f"Saved {out}")
                break

    cv2.destroyAllWindows()
    cv2.waitKey(1)


if __name__ == "__main__":
    main()
