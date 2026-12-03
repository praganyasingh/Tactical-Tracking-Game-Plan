"""
Convert SoccerNet-GSR ground truth (Labels-GameState.json) into tracks.csv
so analyze.py can produce heatmaps / speed profiles right away.

Pitch coords in GSR are metres with origin at the pitch CENTRE; we shift to a
top-left origin (105 x 68) to match analyze.py.

Usage:
    python gt_to_tracks.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json --out tracks.csv
"""
import argparse
import json
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
ap.add_argument("--out", default="tracks.csv")
ap.add_argument("--fps", type=float, default=25.0)
ap.add_argument("--roles", default="player,goalkeeper",
                help="comma-separated roles to keep (referee, other excluded by default)")
args = ap.parse_args()

keep_roles = set(args.roles.split(","))
d = json.load(open(args.labels))

# image_id -> 0-based frame index (from file name 000001.jpg -> 0)
frame_of = {im["image_id"]: int(os.path.splitext(im["file_name"])[0]) - 1
            for im in d["images"]}

rows = []
for a in d["annotations"]:
    attr = a.get("attributes") or {}
    role = attr.get("role")
    if role not in keep_roles or "bbox_pitch" not in a or "bbox_image" not in a:
        continue
    bp, bi = a["bbox_pitch"], a["bbox_image"]
    f = frame_of[a["image_id"]]
    rows.append(dict(
        frame=f, t=f / args.fps, id=a["track_id"],
        px=bi["x_center"], py=bi["y"] + bi["h"],          # foot point in image
        x=bp["x_bottom_middle"] + 52.5,                    # shift to 0..105
        y=bp["y_bottom_middle"] + 34.0,                    # shift to 0..68
        team={"left": 0, "right": 1}.get(attr.get("team"), -1),
        role=role, jersey=attr.get("jersey"),
        cr=0, cg=0, cb=0,
    ))

df = pd.DataFrame(rows).sort_values(["id", "frame"])
df.to_csv(args.out, index=False)
json.dump({"fps": args.fps}, open(args.out.replace(".csv", "_meta.json"), "w"))

print(f"{len(df)} rows, {df['id'].nunique()} tracks, frames {df.frame.min()}-{df.frame.max()}")
print(f"x range: {df.x.min():.1f} .. {df.x.max():.1f}   (pitch is 0..105)")
print(f"y range: {df.y.min():.1f} .. {df.y.max():.1f}   (pitch is 0..68)")
print("Saved", args.out)
