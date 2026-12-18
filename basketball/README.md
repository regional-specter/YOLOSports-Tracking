# Basketball: player tracking and 2D court reconstruction

Fixed-camera basketball footage in, annotated mp4 out:

- **Detection**: Ultralytics YOLO26 (COCO `person`)
- **Tracking**: BoT-SORT through Ultralytics' built-in tracker (`configs/botsort.yaml`)
- **Court filter / mask**: a homography from `cv2.findHomography` maps each player's foot point onto the court; anything outside the lines (+ margin) is dropped: fans, bench, staff. The area outside the court is shaded in the output
- **Moving cameras**: broadcast footage that pans and zooms gets a per-frame homography via SIFT keyframe matching (`camera.py`)
- **Team labels**: k-means on torso colour, with a majority vote per track so a player's label doesn't flicker
- **Output**: OpenCV-drawn ellipses, IDs, path trails, projected court lines, and a top-down minimap where players are shaded balls with bold fading paths. Exported as H.264 mp4 plus a CSV of positions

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

## Team spacing

The analytics layer: how much floor each team covers, live.

For each team, the convex hull of its players' court positions (the smallest convex polygon around them, like a rubber band) is drawn on the 2D court as a translucent polygon with an outline, plus a diamond at the team's centre. Its area is shown in a side panel with a line chart of the last few seconds (`spacing.py`).

- **Offense**: a bigger area usually means better spacing (defenders have more ground to cover).
- **Defense**: a smaller area means a compact defense that can help.
- A team is only measured when at least `spacing.min_players` (4) of its players are known. Players who just left the view count for `hold_frames`, and only tracks with a settled team label are used. Anything less would understate the area, so the panel says "not enough players in view" instead.
- Raw areas per frame go to `<output>_team_spacing.csv`. The on-screen number and chart use a light EMA.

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

### Robustness details

- **Paths break instead of lying**: a path is split when a track goes unseen for more than `motion.max_gap_frames`, or jumps further than a sprint allows (`max_speed_mps` + `jump_tolerance_m`). That catches ID switches and bad foot points.
- **Scoreboard occlusion**: if a box's bottom edge sits on the score bug (`court.occluders`), the box was cut off and its bottom isn't the player's feet. The player's last known position is held instead. Keep this rect tight: a player standing right at the scoreboard edge is indistinguishable from one cut off by it.
- **Team votes skip blurry frames**: no jersey vote while the camera moves more than `teams.max_camera_shift_px` per frame, or for crops under `min_box_height`. The exception is a track with no vote yet, so every player gets a label.
- **Camera cache** stores only camera motion relative to the calibrated frame (plus the settings it depends on), so re-calibrating never reuses a stale court mapping.
- `minimap.position: below` puts the map in a panel under the video (output becomes taller), so it never covers players.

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

## Learning notes

Short versions of the ideas this project is built on.

**The pipeline in one line.** Detect people (YOLO26), link them across frames (BoT-SORT), convert feet from pixels to metres (homography), keep only those on the court, label teams (colour clustering), then draw and measure.

**Homography.** A 3×3 matrix `H` that maps one flat plane to another, here video pixels to court metres. Multiply `[u, v, 1]` by `H` to get `[x', y', w]`, then divide by `w`. That divide is what lets a matrix express perspective (far things look smaller). `H` has 8 degrees of freedom, so it needs at least 4 point pairs. `H⁻¹` goes the other way, which is how court lines and trails get drawn onto the video.

**Why the feet.** `H` is only correct for points on the floor. A head isn't on the floor; the bottom-centre of a box is. Project the feet, and if they land outside the court, that person is a fan, coach or bench player.

**DLT + SVD.** Each point pair becomes rows of a linear system `A·h = 0`. SVD (singular value decomposition) finds the best `h`. The same trick works with points that only lie *on* a line: the projected point must satisfy that line's equation, giving one equation per point (`linefit.py`).

**RANSAC.** Fit using random minimal subsets, count how many points agree, and keep the best fit. Mistakes and moving players become outliers and are ignored.

**Levenberg–Marquardt.** Iterative refinement for errors that aren't linear, like "distance from the hoop = 6.75 m" for the three-point arc. It's a blend of gradient descent and Gauss–Newton.

**Moving cameras.** A camera that only rotates and zooms relates any two frames by a homography, so `H_t = H_ref · R_t`. `R_t` comes from SIFT feature matching (with the ratio test) plus RANSAC against a keyframe. Matching against a keyframe instead of the previous frame avoids drift from adding up small errors.

**YOLO26.** One pass of a neural network outputs boxes, classes and confidences. It's designed end-to-end, without the separate de-duplication step (NMS) older YOLOs needed. A larger `imgsz` helps with small, distant players.

**BoT-SORT.**
1. A Kalman filter predicts where each track moves next.
2. Camera motion compensation (GMC) shifts those predictions when the camera pans.
3. A cost table (box overlap + appearance) is solved with the Hungarian algorithm for the cheapest one-to-one match.
4. Like ByteTrack, it matches high-confidence boxes first, then uses low-confidence ones to keep tracks alive.

**Lab colour + k-means.** Lab separates lightness (L) from colour (a: green↔red, b: blue↔yellow), and distances in it roughly match what people see. Each jersey becomes a colour histogram, k-means groups them around k centres, and every track keeps the majority of its votes.

**EMA smoothing.** `s = α·s + (1−α)·x`: a cheap moving average that favours recent values. Paths break instead of smoothing across a jump faster than a sprint, which usually means an ID switch.

**Convex hull spacing.** The smallest convex polygon around a team's players. Its area is the team's spacing: bigger on offense spreads the defense; smaller on defense means help is close.

**Shaded balls.** For a point on a sphere, the normal is `n = (x, y, √(1−x²−y²))`. Brightness is `max(0, n·L)` (Lambert) plus a highlight `(n·h)^40` (Blinn–Phong).

## Known limitations and next steps

- **Referees** get assigned to whichever team's colours they're closest to. Set `teams.n_clusters: 3` to give them their own cluster (as `sportsmot.yaml` does). On the SportsMOT clip, grey referee shirts and navy Philippines jerseys still get confused sometimes, especially in motion-blurred frames during fast pans.
- **Broadcast calibration drift**: on the demo clip the court overlay is within a few cm at frame 0 and drifts to roughly 0.5 m by the end, mostly on the right half, which was at the distorted edge of the calibrated frame. Fixes: calibrate a second frame and blend, or refine each frame against detected court lines.
- **Players under the scoreboard** have their feet hidden, so their court position is wrong while occluded.
- **Similar kits** (e.g. navy vs black) may cluster poorly. Set `teams.colors` manually, or move to a small jersey classifier.
- **ID switches** happen in tight screens. Try a larger `track_buffer`, a bigger model, or a higher `imgsz`.
- SportsMOT includes ground truth (`gt/gt.txt`, MOT format, players only), so tracking can be scored with HOTA/MOTA (e.g. `TrackEval`).
- A small jersey classifier (a few hundred labelled crops) would be much more reliable than colour clustering.
- Possible additions: ball tracking (COCO `sports ball`, class 32), speed and distance per player from the CSV, heatmaps, possession.
