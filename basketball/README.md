# Basketball: player tracking and 2D court reconstruction

Fixed-camera basketball footage in, annotated mp4 out:

- **Detection**: Ultralytics YOLO26 (COCO `person`)
- **Tracking**: BoT-SORT through Ultralytics' built-in tracker (`configs/botsort.yaml`)
- **Court filter**: a homography from `cv2.findHomography` maps each player's foot point onto the court; anything outside the lines (+ margin) is dropped: fans, bench, staff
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

### Calibration tips

- A second window shows the court diagram with the landmark to click circled in red. Press `n` to skip landmarks you can't see.
- 4 points is the minimum, but **6+ points spread across the court** give a much better fit. Points on both baselines matter most.
- After you press Enter, the yellow projected lines should sit on the real court lines. Mean error under ~5 px is good. Points shown in red were rejected as outliers by RANSAC.
- Lines on the projected court are only right **on the floor plane**. That's why we project the *foot* point (bottom-centre of the box), not the box centre.

## Why filter by projected feet instead of masking the image?

Masking pixels outside the court polygon would cut off far-side players, because their heads and bodies stand above the far sideline in the image. Instead we detect on the full frame, project each box's foot point through the homography, and keep detections whose court coordinates land inside the court. `court.margin` in the config controls how far outside the lines still counts (players step over the baseline on inbounds).

## Footage checklist

- **Fixed camera.** One homography for the whole clip. Small shakes are OK; for slight pans set `gmc_method: sparseOptFlow` in `botsort.yaml`. Broadcast footage that pans and zooms needs a homography per frame (court keypoint detection), which is a later project.
- **Elevated, wide angle.** Overhead or high in the stands, so players overlap less and court lines are visible.
- **At least 4 identifiable landmarks visible.** Corners, lane corners and the half-court line work well.
- 720p–1080p, 25–60 fps. Half-court footage works too: calibrate using that half's landmarks.

## Layout

```
basketball/
├── configs/
│   ├── pipeline.yaml       # model, court margin, teams, drawing, output
│   └── botsort.yaml        # tracker parameters
├── data/
│   ├── videos/             # input footage (git-ignored)
│   ├── calibration/        # homography JSONs + check images
│   └── output/             # rendered videos and CSVs (git-ignored)
├── models/                 # YOLO26 weights (git-ignored)
└── src/bball/
    ├── court.py            # FIBA/NBA dimensions, landmarks, line geometry
    ├── homography.py       # findHomography fit, save/load, projection, court filter
    ├── calibrate.py        # interactive click-to-calibrate tool
    ├── teams.py            # jersey-colour clustering + per-track voting
    ├── minimap.py          # top-down court renderer
    ├── annotate.py         # OpenCV overlay drawing
    └── pipeline.py         # end-to-end CLI
```

## Known limitations and next steps

- **Referees** get assigned to whichever team's colours they're closest to. Set `teams.n_clusters: 3` to give them their own cluster.
- **Similar kits** (e.g. navy vs black) may cluster poorly. Set `teams.colors` manually, or move to a small jersey classifier.
- **ID switches** happen in tight screens. Try a larger `track_buffer`, a bigger model, or a higher `imgsz`.
- Possible additions: ball tracking (COCO `sports ball`, class 32), speed and distance per player from the CSV, heatmaps, possession.
