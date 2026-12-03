"""
Step 3: Clean tracks, compute speed/distance, build heatmaps and speed profiles.

Usage:
    python analyze.py --tracks tracks.csv --outdir results --min-seconds 3
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, Circle, Rectangle
from scipy.ndimage import gaussian_filter
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans

PITCH_L, PITCH_W = 105.0, 68.0
SPRINT_MS = 25 / 3.6      # 25 km/h in m/s
MAX_HUMAN_MS = 12.0       # anything above is almost surely a tracking glitch


# ---------- pitch drawing ----------
def draw_pitch(ax, line="white", bg="#2e7d32"):
    # axis("off") hides the axes background, so paint the grass as a patch instead
    ax.add_patch(Rectangle((-2, -2), PITCH_L + 4, PITCH_W + 4, fc=bg, ec="none", zorder=-1))
    kw = dict(fill=False, ec=line, lw=1.5)
    ax.add_patch(Rectangle((0, 0), PITCH_L, PITCH_W, **kw))
    ax.plot([PITCH_L / 2] * 2, [0, PITCH_W], color=line, lw=1.5)
    ax.add_patch(Circle((PITCH_L / 2, PITCH_W / 2), 9.15, **kw))
    for x0, sign in [(0, 1), (PITCH_L, -1)]:
        ax.add_patch(Rectangle((x0 if sign == 1 else x0 - 16.5, (PITCH_W - 40.32) / 2),
                               16.5, 40.32, **kw))
        ax.add_patch(Rectangle((x0 if sign == 1 else x0 - 5.5, (PITCH_W - 18.32) / 2),
                               5.5, 18.32, **kw))
    ax.set_xlim(-2, PITCH_L + 2)
    ax.set_ylim(PITCH_W + 2, -2)  # y down, matches image convention
    ax.set_aspect("equal")
    ax.axis("off")


# ---------- cleaning ----------
def clean_track(g, fps, win_target=11):
    """Interpolate short gaps, smooth, compute speed (m/s)."""
    g = g.sort_values("frame").set_index("frame")
    full = g.reindex(range(g.index.min(), g.index.max() + 1))
    full[["x", "y"]] = full[["x", "y"]].interpolate(limit=int(fps))  # fill <=1s gaps
    full = full.dropna(subset=["x", "y"])
    if len(full) < 11:
        return None
    win_target = win_target if win_target % 2 else win_target + 1   # must be odd
    win = min(win_target, len(full) // 2 * 2 - 1)
    full["xs"] = savgol_filter(full["x"], win, 2)
    full["ys"] = savgol_filter(full["y"], win, 2)
    dt = np.diff(full.index.values) / fps
    dist = np.hypot(np.diff(full["xs"]), np.diff(full["ys"]))
    speed = np.r_[0, dist / dt]
    speed[speed > MAX_HUMAN_MS] = np.nan                  # ID-switch / homography glitch
    full["speed"] = pd.Series(speed, index=full.index).interpolate().bfill().values
    full["speed"] = savgol_filter(full["speed"], win, 2).clip(0)
    full["t"] = full.index / fps
    return full.reset_index()


# ---------- team clustering ----------
def assign_teams(df):
    per_id = df.groupby("id")[["cr", "cg", "cb"]].median()
    if len(per_id) < 4:
        return {i: 0 for i in per_id.index}
    km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(per_id.values)
    return dict(zip(per_id.index, km.labels_))


# ---------- plots ----------
def heatmap(xs, ys, title, path, sigma=2.5, bin_m=1.0):
    bins = (int(PITCH_L / bin_m), int(PITCH_W / bin_m))
    H, _, _ = np.histogram2d(xs, ys, bins=bins, range=[[0, PITCH_L], [0, PITCH_W]])
    H = gaussian_filter(H, sigma=sigma)
    H = H / H.max() if H.max() > 0 else H
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    draw_pitch(ax)
    ax.imshow(np.ma.masked_less(H.T, 0.03), extent=[0, PITCH_L, PITCH_W, 0],
              cmap="inferno", alpha=0.75, origin="upper", interpolation="bilinear")
    ax.set_title(title, color="black")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def speed_profile(g, title, path):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(g["t"], g["speed"] * 3.6, lw=1.5)
    ax.axhline(SPRINT_MS * 3.6, ls="--", c="red", label="sprint threshold (25 km/h)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("speed (km/h)")
    ax.set_title(title)
    ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def count_sprints(speed, fps, min_dur=1.0):
    above = speed >= SPRINT_MS
    runs, cur = 0, 0
    for a in above:
        cur = cur + 1 if a else 0
        if cur == int(min_dur * fps):
            runs += 1
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default="tracks.csv")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--min-seconds", type=float, default=3.0)
    ap.add_argument("--smooth-window", type=int, default=11,
                    help="Savitzky-Golay window in frames; larger = less jitter in speeds (try 25)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    df = pd.read_csv(args.tracks)
    fps = json.load(open(args.tracks.replace(".csv", "_meta.json")))["fps"]

    # keep points inside the pitch (+ small margin)
    df = df[(df.x.between(-3, PITCH_L + 3)) & (df.y.between(-3, PITCH_W + 3))]
    # drop short, flickery tracks
    keep = df.groupby("id").size()
    df = df[df.id.isin(keep[keep >= args.min_seconds * fps].index)]

    if "team" in df.columns:   # ground-truth labels (gt_to_tracks.py) already carry teams
        teams = df.groupby("id")["team"].first().to_dict()
    else:
        teams = assign_teams(df)
    cleaned, summary = {}, []
    for tid, g in df.groupby("id"):
        c = clean_track(g, fps, args.smooth_window)
        if c is None:
            continue
        cleaned[tid] = c
        summary.append(dict(
            id=tid, team=teams.get(tid, -1),
            seconds=round(len(c) / fps, 1),
            distance_m=round(float(np.sum(c["speed"] / fps)), 1),
            top_speed_kmh=round(float(c["speed"].max() * 3.6), 1),
            avg_speed_kmh=round(float(c["speed"].mean() * 3.6), 1),
            sprints=count_sprints(c["speed"].values, fps),
        ))
        heatmap(c["xs"], c["ys"], f"Player #{tid} (team {teams.get(tid)})",
                f"{args.outdir}/heatmap_player_{tid}.png")
        speed_profile(c, f"Player #{tid} speed profile",
                      f"{args.outdir}/speed_player_{tid}.png")

    # team-level heatmaps
    for team in sorted(set(teams.values())):
        pts = pd.concat([cleaned[i] for i in cleaned if teams.get(i) == team])
        heatmap(pts["xs"], pts["ys"], f"Team {team} occupancy",
                f"{args.outdir}/heatmap_team_{team}.png", sigma=3.5)

    pd.DataFrame(summary).sort_values("distance_m", ascending=False) \
        .to_csv(f"{args.outdir}/player_summary.csv", index=False)
    print(f"Done. {len(summary)} players -> {args.outdir}/")


if __name__ == "__main__":
    main()
