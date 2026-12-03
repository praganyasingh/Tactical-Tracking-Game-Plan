"""
Clean the per-frame homographies:
  1. flag frames whose homography is inconsistent with its temporal neighbours
     (the camera cannot jump), re-checking until stable,
  2. fill short gaps by interpolating between the nearest good frames,
  3. report accuracy vs the ground truth for kept / filled frames.

Usage:
    python refine_homographies.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json ^
        --homographies homographies.json --out homographies_clean.json
"""
import argparse
import json

import cv2
import numpy as np

import homography_per_frame as hpf


def grid_points(w, h):
    """Image points on the ground area where players are (lower 60% of the image)."""
    return np.array([[x * w, y * h] for y in (0.4, 0.55, 0.7, 0.85, 0.95)
                     for x in (0.1, 0.3, 0.5, 0.7, 0.9)], np.float64)


def project(H, pts):
    return cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.asarray(H, np.float64)).reshape(-1, 2)


def deviation(f, proj, good, k):
    """Max distance (m) between frame f's grid projection and a linear prediction
    from its good neighbours within +-k frames (f itself excluded)."""
    nb = [g for g in range(f - k, f + k + 1) if g != f and g in good and good[g]]
    if len(nb) < 4:
        return None
    t = np.array(nb, float)
    P = np.stack([proj[g] for g in nb])               # (m, npts, 2)
    flat = P.reshape(len(nb), -1)
    A = np.stack([np.ones_like(t), t - f], axis=1)
    coef, *_ = np.linalg.lstsq(A, flat, rcond=None)
    pred = coef[0].reshape(-1, 2)                     # prediction at t = f
    return float(np.max(np.linalg.norm(proj[f] - pred, axis=1)))


def pct(a):
    a = np.asarray(a)
    return (f"n={len(a):4d}  median {np.median(a):5.2f} m  "
            f"90th {np.percentile(a, 90):6.2f} m  max {a.max():7.2f} m") if len(a) else "n=0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--homographies", default="homographies.json")
    ap.add_argument("--out", default="homographies_clean.json")
    ap.add_argument("--thresh", type=float, default=2.5, help="max allowed jump vs neighbours (m)")
    ap.add_argument("--window", type=int, default=8, help="neighbour half-window (frames)")
    ap.add_argument("--max-gap", type=int, default=50, help="longest gap to interpolate (frames)")
    args = ap.parse_args()

    lines, people, wpx, hpx, n = hpf.load(args.labels)
    raw = json.load(open(args.homographies))
    Hs = {int(k): (None if v is None else np.array(v)) for k, v in raw["H"].items()}
    G = grid_points(wpx, hpx)
    proj = {f: project(H, G) for f, H in Hs.items() if H is not None}

    # ---- 1. iterative outlier rejection
    good = {f: True for f in proj}
    for it in range(6):
        flagged = []
        for f in sorted(proj):
            if not good[f]:
                continue
            d = deviation(f, proj, good, args.window)
            if d is not None and d > args.thresh:
                flagged.append((d, f))
        if not flagged:
            break
        # only drop the worst few per pass so one outlier can't take out its neighbours
        flagged.sort(reverse=True)
        for _, f in flagged[:max(1, len(flagged) // 3)]:
            good[f] = False
    rejected = sorted(f for f in proj if not good[f])

    # ---- 2. fill gaps by interpolation
    good_idx = sorted(f for f in proj if good[f])
    status, outH = {}, {}
    for f in range(n):
        if f in good and good[f]:
            status[f], outH[f] = "good", Hs[f]
            continue
        prev = [g for g in good_idx if g < f]
        nxt = [g for g in good_idx if g > f]
        if prev and nxt and nxt[0] - prev[-1] - 1 <= args.max_gap:
            p, q = prev[-1], nxt[0]
            a = (f - p) / (q - p)
            Pf = (1 - a) * proj[p] + a * proj[q]
            Hf, _ = cv2.findHomography(G, Pf, 0)
            status[f], outH[f] = "filled", Hf
        else:
            status[f], outH[f] = ("rejected" if f in proj else "missing"), None

    # ---- 3. report vs ground truth
    def errs(sel):
        return [hpf.gt_error(outH[f], people[f]) for f in range(n)
                if status[f] == sel and f in people and outH[f] is not None]
    raw_err = [hpf.gt_error(Hs[f], people[f]) for f in proj if f in people]
    print("ACCURACY vs ground-truth player positions (foot points)")
    print("  before cleaning, all frames with H :", pct(raw_err))
    print("  after cleaning,  kept 'good' frames:", pct(errs("good")))
    print("  after cleaning,  'filled' frames   :", pct(errs("filled")))
    cnt = {s: sum(1 for v in status.values() if v == s) for s in ("good", "filled", "rejected", "missing")}
    print(f"\nCOVERAGE of {n} frames: {cnt}")
    usable = cnt["good"] + cnt["filled"]
    print(f"  usable frames: {usable} ({100 * usable / n:.0f}%)")

    # longest runs with no homography
    runs, start = [], None
    for f in range(n + 1):
        none = f < n and outH[f] is None
        if none and start is None:
            start = f
        if not none and start is not None:
            runs.append((f - start, start, f - 1))
            start = None
    runs.sort(reverse=True)
    print("  longest uncovered runs (length, first, last):", runs[:5])

    json.dump({"origin": raw.get("origin", "centre"), "convention": raw.get("convention"),
               "H": {str(f): (None if outH[f] is None else np.asarray(outH[f]).tolist()) for f in range(n)},
               "status": {str(f): status[f] for f in range(n)}}, open(args.out, "w"))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
