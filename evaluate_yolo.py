"""
Evaluate the YOLO-based pipeline against the SoccerNet-GSR ground truth.

Per frame, detections (projected to the pitch) are matched to ground-truth players
with the Hungarian algorithm (max distance --match-dist metres). Reports
detection recall/precision, position error, ID switches, and per-track distance /
top-speed error versus the true player each track follows.

Usage:
    python evaluate_yolo.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json ^
        --tracks tracks_yolo.csv
"""
import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist

MAX_MS = 12.0


def smooth_speed(xy, fps, win_target=11):
    n = len(xy)
    win_target = win_target if win_target % 2 else win_target + 1
    win = min(win_target, n // 2 * 2 - 1)
    sm = np.stack([savgol_filter(xy[:, 0], win, 2), savgol_filter(xy[:, 1], win, 2)], 1)
    v = np.r_[0, np.hypot(*np.diff(sm, axis=0).T) * fps]
    v[v > MAX_MS] = np.nan
    v = np.where(np.isnan(v), np.nanmedian(v) if np.isfinite(v).any() else 0, v)
    return savgol_filter(v, win, 2).clip(0)


def load_gt(path):
    d = json.load(open(path))
    fo = {im["image_id"]: int(os.path.splitext(im["file_name"])[0]) - 1 for im in d["images"]}
    rows = []
    for a in d["annotations"]:
        if (a.get("attributes") or {}).get("role") in ("player", "goalkeeper") and "bbox_pitch" in a:
            rows.append(dict(frame=fo[a["image_id"]], gid=a["track_id"],
                             x=a["bbox_pitch"]["x_bottom_middle"] + 52.5,
                             y=a["bbox_pitch"]["y_bottom_middle"] + 34.0))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--tracks", default="tracks_yolo.csv")
    ap.add_argument("--match-dist", type=float, default=3.0, help="max pitch distance (m) for a match")
    ap.add_argument("--min-frames", type=int, default=50)
    ap.add_argument("--purity", type=float, default=0.8)
    ap.add_argument("--win", type=int, default=11, help="smoothing window (frames) for speeds")
    args = ap.parse_args()

    gt = load_gt(args.labels)
    tr = pd.read_csv(args.tracks)
    fps = json.load(open(args.tracks.replace(".csv", "_meta.json")))["fps"]
    frames = sorted(tr.frame.unique())
    gt = gt[gt.frame.isin(frames)]

    gt_by = {f: g for f, g in gt.groupby("frame")}
    matches = []                                   # (frame, yolo_id, gt_id, dist)
    for f, D in tr.groupby("frame"):
        G = gt_by.get(f)
        if G is None or G.empty:
            continue
        cost = cdist(D[["x", "y"]].values, G[["x", "y"]].values)
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] <= args.match_dist:
                matches.append((f, int(D.id.iloc[i]), int(G.gid.iloc[j]), float(cost[i, j])))
    M = pd.DataFrame(matches, columns=["frame", "yid", "gid", "dist"])

    n_gt, n_det = len(gt), len(tr)
    print(f"Frames evaluated: {len(frames)}  ({frames[0]}..{frames[-1]})")
    print(f"Ground-truth player-frames: {n_gt}   YOLO detections: {n_det}   matched: {len(M)}")
    print(f"\nDETECTION   recall {100 * len(M) / n_gt:.0f}%  (of real players found)"
          f"   precision {100 * len(M) / n_det:.0f}%  (detections that are real players;"
          f" the rest are referees, spectators, false hits or badly projected)")
    if M.empty:
        raise SystemExit("No matches - check that tracks and labels use the same pitch coordinates")
    print(f"POSITION    matched error median {M.dist.median():.2f} m   90th {M.dist.quantile(0.9):.2f} m")

    # ID switches: for each true player, how often does the matched YOLO id change over time
    sw = 0
    for gid, g in M.sort_values("frame").groupby("gid"):
        ids = g.yid.values
        sw += int((ids[1:] != ids[:-1]).sum())
    n_players = M.gid.nunique()
    print(f"IDENTITY    {n_players} true players matched; {sw} ID switches "
          f"({sw / n_players:.1f} per player); YOLO used {M.yid.nunique()} track IDs for them")

    # per-track distance / top speed
    rows = []
    trk = tr.set_index(["frame", "id"])
    gtk = gt.set_index(["frame", "gid"])
    for yid, g in M.groupby("yid"):
        dom, cnt = Counter(g.gid).most_common(1)[0]
        if cnt / len(g) < args.purity:
            continue
        fs = sorted(g[g.gid == dom].frame)
        segs, cur = [], [fs[0]]
        for f in fs[1:]:
            (cur.append(f) if f == cur[-1] + 1 else (segs.append(cur), cur := [f]))
        segs.append(cur)
        for seg in segs:
            if len(seg) < args.min_frames:
                continue
            yp = np.array([trk.loc[(f, yid), ["x", "y"]].values for f in seg], float)
            gp = np.array([gtk.loc[(f, dom), ["x", "y"]].values for f in seg], float)
            yv, gv = smooth_speed(yp, fps, args.win), smooth_speed(gp, fps, args.win)
            rows.append(dict(yid=yid, gid=dom, n=len(seg), gd=gv.sum() / fps, yd=yv.sum() / fps,
                             gt_top=gv.max() * 3.6, y_top=yv.max() * 3.6,
                             verr=float(np.median(np.abs(yv - gv)) * 3.6)))
    if not rows:
        print("\nNo track was long and pure enough for a speed comparison (try --min-frames 30 or --purity 0.6)")
        return
    R = pd.DataFrame(rows)
    pct = 100 * (R.yd - R.gd) / R.gd.clip(lower=1e-6)
    print(f"\nSPEEDS from {len(R)} clean track segments (>= {args.min_frames} frames, >= {int(args.purity * 100)}% one player)")
    print(f"  distance error   median {pct.abs().median():.1f} %   90th {pct.abs().quantile(0.9):.1f} %   (mean bias {pct.mean():+.1f} %)")
    print(f"  speed error      median {R.verr.median():.2f} km/h   90th {R.verr.quantile(0.9):.2f} km/h")
    print(f"  top-speed error  median {(R.y_top - R.gt_top).abs().median():.1f} km/h")
    print("\n  worst 5 by distance error:   yolo_id  true_id  frames  true_m  ours_m")
    for r in R.reindex((R.yd - R.gd).abs().sort_values(ascending=False).index).head(5).itertuples():
        print(f"                               {r.yid:>7} {r.gid:>8} {r.n:>7} {r.gd:7.1f} {r.yd:7.1f}")


if __name__ == "__main__":
    main()
