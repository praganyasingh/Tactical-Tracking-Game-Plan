"""
Does the cleaned homography give trustworthy speeds / distances?

Takes the ground-truth player boxes (image foot points), projects them to the pitch
with OUR per-frame homographies, and compares per-player distance and top speed
against the ground-truth pitch positions - same smoothing for both.
Only frames with status 'good' are used (filled frames are ignored).

Usage:
    python validate_speeds.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json ^
        --homographies homographies_clean.json
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np
from scipy.signal import savgol_filter

MAX_MS = 12.0


def smooth_speed(xy, fps):
    """xy: (n,2) metres on consecutive frames -> smoothed positions, speed (m/s)."""
    n = len(xy)
    win = min(11, n // 2 * 2 - 1)
    sm = np.stack([savgol_filter(xy[:, 0], win, 2), savgol_filter(xy[:, 1], win, 2)], 1)
    v = np.r_[0, np.hypot(*np.diff(sm, axis=0).T) * fps]
    v[v > MAX_MS] = np.nan
    v = np.where(np.isnan(v), np.nanmedian(v) if np.isfinite(v).any() else 0, v)
    return sm, savgol_filter(v, win, 2).clip(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--homographies", default="homographies_clean.json")
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--min-frames", type=int, default=50, help="shortest contiguous segment to evaluate")
    args = ap.parse_args()

    d = json.load(open(args.labels))
    hj = json.load(open(args.homographies))
    status = {int(k): v for k, v in hj["status"].items()}
    Hs = {int(k): np.array(v) for k, v in hj["H"].items() if v is not None}
    frame_of = {im["image_id"]: int(os.path.splitext(im["file_name"])[0]) - 1 for im in d["images"]}

    # per track: frame -> (gt_xy, proj_xy)
    tr = defaultdict(dict)
    for a in d["annotations"]:
        if (a.get("attributes") or {}).get("role") not in ("player", "goalkeeper"):
            continue
        if "bbox_pitch" not in a or "bbox_image" not in a:
            continue
        f = frame_of[a["image_id"]]
        if status.get(f) != "good" or f not in Hs:
            continue
        bi, bp = a["bbox_image"], a["bbox_pitch"]
        foot = np.array([[[bi["x_center"], bi["y"] + bi["h"]]]], np.float64)
        p = cv2.perspectiveTransform(foot, Hs[f])[0, 0]
        tr[a["track_id"]][f] = (np.array([bp["x_bottom_middle"], bp["y_bottom_middle"]]), p)

    rows, pos_err = [], []
    for tid, fr in tr.items():
        fs = sorted(fr)
        segs, cur = [], [fs[0]]
        for f in fs[1:]:
            if f == cur[-1] + 1:
                cur.append(f)
            else:
                segs.append(cur); cur = [f]
        segs.append(cur)
        for seg in segs:
            if len(seg) < args.min_frames:
                continue
            gt = np.array([fr[f][0] for f in seg]); pr = np.array([fr[f][1] for f in seg])
            pos_err.extend(np.linalg.norm(gt - pr, axis=1))
            g_sm, g_v = smooth_speed(gt, args.fps)
            p_sm, p_v = smooth_speed(pr, args.fps)
            g_dist = float(g_v.sum() / args.fps); p_dist = float(p_v.sum() / args.fps)
            rows.append(dict(id=tid, frames=len(seg), g_dist=g_dist, p_dist=p_dist,
                             g_top=g_v.max() * 3.6, p_top=p_v.max() * 3.6,
                             v_err=float(np.median(np.abs(g_v - p_v)) * 3.6)))

    if not rows:
        raise SystemExit("No segments long enough - lower --min-frames")
    pe = np.array(pos_err)
    dist_pct = np.array([100 * (r["p_dist"] - r["g_dist"]) / max(r["g_dist"], 1e-6) for r in rows])
    top_err = np.array([r["p_top"] - r["g_top"] for r in rows])
    v_err = np.array([r["v_err"] for r in rows])

    print(f"Evaluated {len(rows)} player segments (>= {args.min_frames} contiguous good frames)\n")
    print(f"POSITION error      median {np.median(pe):.2f} m   90th {np.percentile(pe, 90):.2f} m")
    print(f"DISTANCE error      median {np.median(np.abs(dist_pct)):.1f} %   90th {np.percentile(np.abs(dist_pct), 90):.1f} %"
          f"   (mean bias {dist_pct.mean():+.1f} %)")
    print(f"SPEED error         median |v_ours - v_true| = {np.median(v_err):.2f} km/h   90th {np.percentile(v_err, 90):.2f} km/h")
    print(f"TOP-SPEED error     median {np.median(np.abs(top_err)):.1f} km/h   90th {np.percentile(np.abs(top_err), 90):.1f} km/h")
    print("\nworst 5 segments by distance error:")
    print("  id  frames  true_dist  our_dist  true_top  our_top")
    for r in sorted(rows, key=lambda r: -abs(r["p_dist"] - r["g_dist"]))[:5]:
        print(f"  {r['id']:>3} {r['frames']:>6}  {r['g_dist']:8.1f}  {r['p_dist']:8.1f}  {r['g_top']:7.1f}  {r['p_top']:7.1f}")
    med = np.median(np.abs(dist_pct))
    verdict = ("GOOD: speeds/distances look trustworthy" if med < 10 else
               "OK for heatmaps, but speeds are rough" if med < 25 else
               "NOT good enough for speeds; heatmaps only")
    print("\nVerdict:", verdict)


if __name__ == "__main__":
    main()
