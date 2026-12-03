# Tactical Object Tracking & Possession Heatmap Generator — Roadmap

## 1. Final output (what "done" looks like)
- Annotated video with player boxes + persistent IDs
- Per-player heatmap on a top-down pitch
- Per-team occupancy heatmap
- Per-player speed profile (km/h vs time), distance covered, top speed, sprint count
- `player_summary.csv` with all metrics

## 2. Pipeline

```
video -> [YOLOv8 detect] -> [ByteTrack/BoT-SORT/DeepSORT track IDs]
      -> foot point (bbox bottom-centre)
      -> [Homography H: pixels -> pitch metres]
      -> clean (gap fill, smoothing, outlier removal)
      -> speed / distance / sprints
      -> heatmaps + speed plots + CSV
```

## 3. Tool stack
| Stage | Tool | Why |
|---|---|---|
| Detection | Ultralytics YOLOv8 (`yolov8m.pt`, or `yolov8x` for accuracy) | Pretrained on COCO, "person" class works out of the box |
| Tracking | Built-in ByteTrack / BoT-SORT in Ultralytics; optional `deep-sort-realtime` | Persistent IDs. DeepSORT adds appearance embeddings (better after occlusion) |
| Geometry | OpenCV (`findHomography`, `perspectiveTransform`) | Pixel -> pitch mapping |
| Data | NumPy, Pandas, SciPy (`savgol_filter`, `gaussian_filter`) | Smoothing, metrics, heatmap blur |
| Team split | scikit-learn KMeans on jersey colour | Unsupervised, no labels needed |
| Viz | Matplotlib (optionally `mplsoccer`) | Pitch drawing + heatmaps |
| Optional UI | Streamlit | Upload clip -> get results |
| Optional automation | Roboflow pitch-keypoint model | Auto-homography instead of manual clicks |

Hardware: GPU strongly recommended (free Colab/Kaggle T4 is enough). CPU works for 10-20 s clips with `yolov8n`.

## 4. Phased plan

### Phase 0 — Setup (Day 1)
```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```
Get data: SoccerNet tracking clips, Kaggle football datasets, or a short (10–30 s) YouTube tactical-cam clip you're allowed to use. Best starting point: **a fixed tactical/overhead camera** (no panning = one homography for whole clip).

### Phase 1 — Detection (Day 2)
Run YOLOv8 on the clip, check that players are found. Tune `conf` and `imgsz` (1280 helps with small, far players). Filter to class 0 (person).

### Phase 2 — Tracking (Days 3–4)
Use `model.track(..., persist=True, tracker="bytetrack.yaml")`. Evaluate ID switches visually on the annotated video. Try `botsort.yaml` (has camera-motion compensation, useful for panning broadcast cameras). For occlusion-heavy clips, swap in DeepSORT.

### Phase 3 — Homography (Days 5–6)
Run `calibrate.py`. Click ≥4 landmarks (ideally 6–8, spread widely, not collinear) and enter their real pitch coordinates. Pitch template: 105×68 m, origin top-left, x along length.

Cheat-sheet of landmark coordinates (metres):
| Landmark | (x, y) |
|---|---|
| Top-left corner | (0, 0) |
| Bottom-left corner | (0, 68) |
| Halfway line top / bottom | (52.5, 0) / (52.5, 68) |
| Centre spot | (52.5, 34) |
| Left penalty box corners | (0, 13.85), (16.5, 13.85), (16.5, 54.15), (0, 54.15) |
| Left 6-yd box corners | (0, 24.85), (5.5, 24.85), (5.5, 43.15), (0, 43.15) |
| Penalty spot (left) | (11, 34) |

Check the printed reprojection error — aim for < ~1 m.

Panning broadcast cameras: homography changes every frame. Options: (a) start with fixed-camera clips, (b) estimate frame-to-frame homography with ORB/optical flow and chain it, (c) detect pitch keypoints per frame with a trained model (Roboflow "football-field-detection").

### Phase 4 — Cleaning and metrics (Days 7–8)
- Use foot point, not box centre (it's on the ground plane — essential for homography accuracy)
- Drop points outside pitch, drop tracks < 3 s
- Interpolate gaps ≤ 1 s, Savitzky–Golay smooth positions
- Speed = distance / dt; discard > 12 m/s (tracking glitches)
- Sprint = ≥ 25 km/h sustained for ≥ 1 s

### Phase 5 — Visualization (Days 9–10)
2D histogram on 1 m bins → Gaussian blur → overlay on pitch. Per-player + per-team. Speed-profile plots.

### Phase 6 — Polish (Days 11–14)
- Team classification via jersey colour (included), exclude referee/goalkeepers (3rd cluster)
- Ball tracking (fine-tune YOLO on a ball dataset) -> real possession stats
- Streamlit app, README with GIFs, evaluation section

## 5. Running it
```bash
python calibrate.py --video clip.mp4 --out homography.json
python track.py     --video clip.mp4 --homography homography.json --out tracks.csv --annotate annotated.mp4
python analyze.py   --tracks tracks.csv --outdir results
```
Outputs land in `results/`: `heatmap_player_<id>.png`, `speed_player_<id>.png`, `heatmap_team_<0|1>.png`, `player_summary.csv`.

## 6. Known pitfalls
- **ID switches** → inflate distance. Mitigate with BoT-SORT/DeepSORT, speed clipping, and manual ID merging.
- **Bad homography** → wrong speeds. Validate: a player walking 5 m should read ~5 m.
- **Referees/subs picked up** → cluster on colour with k=3 and drop the odd one.
- **Camera zoom/pan** → fixed homography invalid; see Phase 3.
- **Speed realism**: human top speed ≈ 10–12 m/s; anything above is noise.

## 7. Upgrades (resume boosters)
1. Ball detection + possession (nearest player to ball)
2. Pass network / Voronoi pitch control
3. Automatic pitch keypoint detection (no manual clicks)
4. Fine-tune YOLO on football-specific data (players/ref/GK/ball)
5. Streamlit dashboard + deployment
6. Quantitative evaluation with MOTA/IDF1 on SoccerNet ground truth
