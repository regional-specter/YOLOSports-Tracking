<div align="center">
<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/47dca084-5e11-4f9d-8d66-41975519c06c" />


# Basketball: player tracking and 2D court reconstruction
</div>

Fixed-camera basketball footage in, annotated mp4 out:

- **Detection**: Ultralytics YOLO26 (COCO `person`)
- **Tracking**: BoT-SORT through Ultralytics' built-in tracker (`configs/botsort.yaml`)
- **Court filter / mask**: a homography from `cv2.findHomography` maps each player's foot point onto the court; anything outside the lines (+ margin) is dropped: fans, bench, staff. The area outside the court is shaded in the output
- **Moving cameras**: broadcast footage that pans and zooms gets a per-frame homography via SIFT keyframe matching (`camera.py`)
- **Team labels**: k-means on torso colour, with a majority vote per track so a player's label doesn't flicker
- **Output**: OpenCV-drawn ellipses, IDs, path trails, projected court lines, a top-down minimap with legend, exported as H.264 mp4 plus a CSV of positions

## Setup

```bash
cd basketball
uv sync                      # creates .venv with ultralytics, opencv, lap, ...
```

YOLO26 weights download into `models/` the first time you run. Change the model size in `configs/pipeline.yaml` (`yolo26n` fastest … `yolo26x` most accurate). The default device is `mps` (Apple Silicon GPU).

## Workflow

```bash
# 1. Put footage in data/videos/
# 2. Calibrate once per camera position: click court landmarks
uv run bball-calibrate --video data/videos/game.mp4 --standard fiba   # or nba

# 3. Run the pipeline
uv run bball-track --video data/videos/game.mp4 --max-frames 300 --show   # quick test
uv run bball-track --video data/videos/game.mp4                           # full run
```

Outputs go to `data/output/<name>_tracked.mp4` and `<name>_tracked.csv`. Calibration files go to `data/calibration/<name>.json`, with a `_check.jpg` showing the projected court lines.

## Broadcast footage (SportsMOT)

SportsMOT sequences are folders of frames (`img1/000001.jpg …`) from broadcast cameras that pan and zoom. The demo clip `v_-6Os86HzwCs_c009` (FIBA Women's Asia Cup 2019, AUS vs PHI) runs like this:

```bash
# frames -> mp4 (25 fps, from seqinfo.ini)
ffmpeg -framerate 25 -i data/v_-6Os86HzwCs_c009/img1/%06d.jpg -c:v libx264 -crf 16 -pix_fmt yuv420p \
    data/videos/v_-6Os86HzwCs_c009.mp4

# calibration from points on court lines (corners aren't visible in broadcast frames)
uv run bball-calibrate-lines --video data/videos/v_-6Os86HzwCs_c009.mp4 \
    --obs data/calibration/v_-6Os86HzwCs_c009_lines.json

# track with the broadcast config (moving camera, 3 clusters incl. referees)
uv run bball-track --video data/videos/v_-6Os86HzwCs_c009.mp4 --config configs/sportsmot.yaml
```

How the moving-camera part works:

1. **Calibrate one frame** (frame 0 here) from *points on lines*, not corners. Every image point that lies on a known court line (sideline, half-court line, key edges) gives one linear constraint on the homography. The three-point arcs are added in a nonlinear refinement. See `linefit.py`. The observation file lists pixel points per named line, and line names come from `CourtSpec.line_features()` / `arc_features()`.
2. **Propagate to every frame.** The camera rotates and zooms about a fixed point, so any two frames are related by a homography. Each frame is matched to a keyframe with SIFT + RANSAC (players are rejected as outliers, and the scoreboard is masked via `camera.ignore_rects`). A new keyframe is taken when matches run low. The result is cached in `data/output/.<name>_camera.npy`.
3. Trails are stored in **court coordinates** and re-projected each frame, so they stay on the floor while the camera moves.

### Calibration tips

- A second window shows the court diagram with the landmark to click circled in red. Press `n` to skip landmarks you can't see.
- 4 points is the minimum, but **6+ points spread across the court** give a much better fit. Points on both baselines matter most.
- After you press Enter, the yellow projected lines should sit on the real court lines. Mean error under ~5 px is good. Points shown in red were rejected as outliers by RANSAC.
- Lines on the projected court are only right **on the floor plane**. That's why we project the *foot* point (bottom-centre of the box), not the box centre.

## Why filter by projected feet instead of masking the image?

Masking pixels outside the court polygon would cut off far-side players, because their heads and bodies stand above the far sideline in the image. Instead we detect on the full frame, project each box's foot point through the homography, and keep detections whose court coordinates land inside the court. `court.margin` in the config controls how far outside the lines still counts (players step over the baseline on inbounds).

## Footage checklist

- **Fixed camera is easiest**: one homography for the whole clip. Panning/zooming broadcast footage works with `camera.mode: moving` (see above), as long as the camera doesn't cut to a different angle.
- **Elevated, wide angle.** Overhead or high in the stands, so players overlap less and court lines are visible.
- **At least 4 identifiable landmarks visible.** Corners, lane corners and the half-court line work well.
- 720p–1080p, 25–60 fps. Half-court footage works too: calibrate using that half's landmarks.

## Layout

```
basketball/
├── configs/
│   ├── pipeline.yaml       # defaults: model, camera, court margin, teams, drawing, output
│   ├── sportsmot.yaml      # broadcast overrides (`base: pipeline.yaml`)
│   ├── botsort.yaml        # tracker, fixed camera
│   └── botsort_broadcast.yaml  # tracker, moving camera (GMC on)
├── data/
│   ├── videos/             # input footage (git-ignored)
│   ├── calibration/        # homography JSONs, line observations, check images
│   ├── v_…_c009/           # SportsMOT frames + gt (git-ignored)
│   └── output/             # rendered videos and CSVs (git-ignored)
├── models/                 # YOLO26 weights (git-ignored)
└── src/bball/
    ├── court.py            # FIBA/NBA dimensions, landmarks, line geometry
    ├── homography.py       # findHomography fit, save/load, projection, court filter
    ├── calibrate.py        # interactive click-to-calibrate tool (corner/landmark points)
    ├── linefit.py          # calibrate from points on lines + arcs (broadcast frames)
    ├── camera.py           # per-frame homographies for panning/zooming cameras
    ├── teams.py            # jersey-colour clustering + per-track voting
    ├── minimap.py          # top-down court renderer
    ├── annotate.py         # OpenCV overlay drawing
    └── pipeline.py         # end-to-end CLI
```

## Known limitations and next steps

- **Referees** get assigned to whichever team's colours they're closest to. Set `teams.n_clusters: 3` to give them their own cluster (as `sportsmot.yaml` does). On the SportsMOT clip, grey referee shirts and navy Philippines jerseys still get confused sometimes, especially in motion-blurred frames during fast pans.
- **Broadcast calibration drift**: on the demo clip the court overlay is within a few cm at frame 0 and drifts to roughly 0.5 m by the end, mostly on the right half, which was at the distorted edge of the calibrated frame. Fixes: calibrate a second frame and blend, or refine each frame against detected court lines.
- **Players under the scoreboard** have their feet hidden, so their court position is wrong while occluded.
- **Similar kits** (e.g. navy vs black) may cluster poorly. Set `teams.colors` manually, or move to a small jersey classifier.
- **ID switches** happen in tight screens. Try a larger `track_buffer`, a bigger model, or a higher `imgsz`.
- SportsMOT includes ground truth (`gt/gt.txt`, MOT format, players only), so tracking can be scored with HOTA/MOTA (e.g. `TrackEval`).
- A small jersey classifier (a few hundred labelled crops) would be much more reliable than colour clustering.
- Possible additions: ball tracking (COCO `sports ball`, class 32), speed and distance per player from the CSV, heatmaps, possession.
