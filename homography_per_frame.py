"""
Build a per-frame homography (image px -> pitch metres, origin at pitch CENTRE,
same convention as the GSR ground truth) from the annotated pitch lines.

Method: fit a straight line to each straight pitch line, intersect every
(vertical-line, horizontal-line) pair -> point correspondences -> RANSAC homography.
The sign convention of the pitch axes is auto-detected by checking against the
ground-truth player positions.

Usage:
    python homography_per_frame.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json --out homographies.json
"""
import argparse
import json
import os

import cv2
import numpy as np

# straight pitch lines in centred metres: name -> (axis, value)
#   ('x', v) means the vertical-in-pitch line x = v ; ('y', v) means y = v
PITCH_LINES = {
    "Side line top": ("y", -34.0), "Side line bottom": ("y", 34.0),
    "Side line left": ("x", -52.5), "Side line right": ("x", 52.5),
    "Middle line": ("x", 0.0),
    "Big rect. left main": ("x", -36.0), "Big rect. left top": ("y", -20.16),
    "Big rect. left bottom": ("y", 20.16),
    "Big rect. right main": ("x", 36.0), "Big rect. right top": ("y", -20.16),
    "Big rect. right bottom": ("y", 20.16),
    "Small rect. left main": ("x", -47.0), "Small rect. left top": ("y", -9.16),
    "Small rect. left bottom": ("y", 9.16),
    "Small rect. right main": ("x", 47.0), "Small rect. right top": ("y", -9.16),
    "Small rect. right bottom": ("y", 9.16),
}
VARIANTS = [(1, 1), (1, -1), (-1, 1), (-1, -1)]   # (sx, sy) axis sign conventions


def fit_lines(lines_img, wpx, hpx):
    """name -> homogeneous image line (a, b, c) fitted by total least squares."""
    out = {}
    for name, pts in lines_img.items():
        if name not in PITCH_LINES or len(pts) < 2:
            continue
        P = np.array([[p["x"] * wpx, p["y"] * hpx] for p in pts], np.float32)
        if np.ptp(P, axis=0).max() < 40:          # too short to fit reliably
            continue
        vx, vy, x0, y0 = cv2.fitLine(P, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        out[name] = np.array([vy, -vx, vx * y0 - vy * x0])
    return out


def frame_homography(lines_img, wpx, hpx, variant):
    sx, sy = variant
    fitted = fit_lines(lines_img, wpx, hpx)
    xs = [n for n in fitted if PITCH_LINES[n][0] == "x"]
    ys = [n for n in fitted if PITCH_LINES[n][0] == "y"]
    src, dst = [], []
    for a in xs:
        for b in ys:
            p = np.cross(fitted[a], fitted[b])
            if abs(p[2]) < 1e-9:
                continue
            p = p / p[2]
            if not (-0.3 * wpx < p[0] < 1.3 * wpx and -0.3 * hpx < p[1] < 1.3 * hpx):
                continue                         # too much extrapolation
            src.append(p[:2])
            dst.append((sx * PITCH_LINES[a][1], sy * PITCH_LINES[b][1]))
    if len(src) < 4:
        return None
    dst_a = np.array(dst)
    if len(set(np.round(dst_a[:, 0], 2))) < 2 or len(set(np.round(dst_a[:, 1], 2))) < 2:
        return None                              # degenerate (collinear) set
    H, _ = cv2.findHomography(np.array(src, np.float32), dst_a.astype(np.float32),
                              cv2.RANSAC, 1.5)
    return H


def gt_error(H, anns, wpx_unused=None):
    """Median error (m) projecting GT foot points with H vs GT pitch positions."""
    errs = []
    for a in anns:
        bi, bp = a["bbox_image"], a["bbox_pitch"]
        foot = np.array([[[bi["x_center"], bi["y"] + bi["h"]]]], np.float64)
        p = cv2.perspectiveTransform(foot, H)[0, 0]
        errs.append(np.hypot(p[0] - bp["x_bottom_middle"], p[1] - bp["y_bottom_middle"]))
    return float(np.median(errs)) if errs else np.inf


def load(labels_path):
    d = json.load(open(labels_path))
    img = {im["image_id"]: im for im in d["images"]}
    frame_of = {k: int(os.path.splitext(v["file_name"])[0]) - 1 for k, v in img.items()}
    lines, people = {}, {}
    for a in d["annotations"]:
        f = frame_of[a["image_id"]]
        if a.get("supercategory") == "pitch" and "lines" in a:
            lines[f] = a["lines"]
        elif (a.get("attributes") or {}).get("role") in ("player", "goalkeeper") \
                and "bbox_pitch" in a and "bbox_image" in a:
            people.setdefault(f, []).append(a)
    first = d["images"][0]
    return lines, people, first["width"], first["height"], len(d["images"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="homographies.json")
    args = ap.parse_args()

    lines, people, wpx, hpx, n_frames = load(args.labels)

    # --- pick the axis-sign convention that best matches the ground truth
    # only frames where a homography can be built at all (sign convention doesn't matter for this)
    pool = [f for f in sorted(lines) if f in people
            and frame_homography(lines[f], wpx, hpx, (1, 1)) is not None]
    print(f"{len(pool)}/{n_frames} frames have enough straight lines for a homography")
    probe = pool[::max(1, len(pool) // 40)][:40]      # spread over the clip
    best, best_err = None, np.inf
    for v in VARIANTS:
        errs = []
        for f in probe:
            H = frame_homography(lines[f], wpx, hpx, v)
            if H is not None:
                errs.append(gt_error(H, people[f]))
        e = np.median(errs) if len(errs) >= 3 else np.inf
        print(f"convention sx={v[0]:+d} sy={v[1]:+d}: median GT error {e:.2f} m "
              f"({len(errs)} usable frames)")
        if e < best_err:
            best, best_err = v, e
    if best is None or not np.isfinite(best_err):
        raise SystemExit("Could not find a usable convention - too few frames with enough lines")
    print("Using convention", best)

    # --- compute all frames
    result, errs = {}, []
    for f in range(n_frames):
        H = frame_homography(lines[f], wpx, hpx, best) if f in lines else None
        result[str(f)] = None if H is None else H.tolist()
        if H is not None and f in people:
            errs.append(gt_error(H, people[f]))
    ok = sum(v is not None for v in result.values())
    print(f"Homography found for {ok}/{n_frames} frames")
    if errs:
        errs = np.array(errs)
        print(f"GT foot-point error per frame: median {np.median(errs):.2f} m, "
              f"90th percentile {np.percentile(errs, 90):.2f} m")

    json.dump({"origin": "centre", "convention": best, "H": result}, open(args.out, "w"))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
