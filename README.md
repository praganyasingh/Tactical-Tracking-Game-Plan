# Tactical Object Tracking & Possession Heatmap Generator

Turns a football broadcast clip into **player heatmaps, team occupancy maps, speed profiles, a
top-down radar video and a game plan** (recommended changes to team shape plus an estimated win-probability
what-if), and measures how accurate the tracking is against ground-truth labels.

## Pipeline

```
frames -> clip.mp4
   |
   +-> pitch-line labels --> per-frame homography (pixels -> pitch metres) --> clean / fill gaps
   |
clip.mp4 --> YOLOv8 + BoT-SORT tracker --> foot points --> project with that frame's homography
   |
   +--> smoothing, speed, distance, sprints --> heatmaps, speed plots, player_summary.csv
   +--> radar.mp4 (top-down view)
   +--> evaluation against the SoccerNet-GSR ground truth
   +--> strategy.py: team shape -> recommendations -> what-if win probability
```

| Script | Purpose |
|---|---|
| `run_pipeline.py` | **Runs every step for one sequence** and writes `outputs/<sequence>/` |
| `app.py` | Streamlit dashboard over the outputs |
| `frames_to_video.py` | Joins the dataset's frames into `clip.mp4` |
| `homography_per_frame.py` | Fits a pixel -> pitch homography for each frame from labelled pitch lines |
| `refine_homographies.py` | Rejects inconsistent frames, fills short gaps |
| `validate_speeds.py` | Checks that the homographies give trustworthy speeds |
| `track_project.py` | YOLO + tracker, projects each detection to the pitch |
| `analyze.py` | Smoothing, speeds, distance, sprints, heatmaps |
| `make_radar.py` | Top-down radar video |
| `strategy.py` | Game plan: team-shape recommendations and a what-if win probability |
| `evaluate_yolo.py` | Detection, identity, position and speed accuracy vs ground truth |
| `diag_lines.py` | Debug helper: which pitch lines are visible per frame |

## Setup

```
pip install -r requirements.txt
```

Dataset (SoccerNet Game State Reconstruction, from Hugging Face):

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="SoccerNet/SN-GSR-2025", repo_type="dataset",
                  local_dir="SoccerNet/SN-GSR-2025")
```
Unzip `valid.zip` so that `SoccerNet\SN-GSR-2025\valid\SNGS-021\{img1, Labels-GameState.json}` exists.

## Run

```
python run_pipeline.py --seq-root SoccerNet\SN-GSR-2025\valid --name SNGS-021
streamlit run app.py --theme.base dark
```
Useful options: `--model yolov8n.pt` (faster), `--tracker bytetrack.yaml`, `--smooth-window 35`,
`--force` (redo finished steps), `--skip-eval`. Finished steps are skipped automatically.

## Results (sequence SNGS-021, frames 234-749)

| Stage | Result |
|---|---|
| Camera model | median 0.58 m error; usable on 451 of 750 frames (60%) |
| Player positions | median 0.57 m, 90th percentile 1.85 m |
| Detection | recall 83%, precision 61% |
| Identity tracking | about 4.8 ID switches per player |
| Distance covered | median error 8.7%, 90th percentile 18% (smoothing window 35) |
| Speed | median error 1.3 km/h; top-speed error about 5 km/h |

Heatmaps are the most reliable output. Speeds and distances are approximate.

## Limitations

* **The camera model uses the dataset's pitch-line labels.** For an arbitrary video you would need an
  automatic pitch-line / keypoint detector; this is the main step between this project and a general tool.
* The first 234 frames of the evaluated clip show too few pitch lines for a homography and are excluded.
* Evaluated on one 30-second sequence; generalisation to other sequences is untested.
* Referees and other people are tracked too (precision 61%), and the tracker splits some players across IDs,
  so per-player totals can be fragmented.
* Heavy smoothing (needed to suppress jitter) flattens sprints, so sprint counts and top speeds are biased low.

## Ideas for future work

Automatic pitch-keypoint detection, ball detection and possession statistics, track stitching to cut ID
switches, referee filtering by a third colour cluster, evaluation on more sequences.

## Game plan and win probability

`strategy.py` (step 9, also run by `run_pipeline.py`) measures each team's shape from the pitch-plane tracks:
length, width, back-line height, gaps between lines, share of pitch controlled (nearest-player grid) and
pressure on the opponent. Measures outside a reference range become recommendations. The recommended changes
are then applied to the real tracked positions and everything is measured again; the change in the
team-shape index gives the estimated win probability "now" vs "with the plan".

**This is not a trained forecast.** A single clip contains no match results, so the reference ranges, weights
and curve steepness (constants at the top of `strategy.py`) are assumptions, and a short clip cannot show how
a team plays over 90 minutes. Use the number to compare before and after. Making it a real predictor means
fitting the weights on historical match data (future work). Referees are filtered out by shirt colour, and
goalkeepers are excluded from the shape measures.
