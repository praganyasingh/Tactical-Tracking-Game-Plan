"""
Render a top-down 'radar' video: tracked players as coloured dots (by team) with short
trails, moving over a pitch diagram.

Usage:
    python make_radar.py --tracks outputs\\SNGS-021\\tracks_yolo.csv ^
        --summary outputs\\SNGS-021\\results\\player_summary.csv --out outputs\\SNGS-021\\radar.mp4
"""
import argparse
import json
from collections import defaultdict, deque

import cv2
import numpy as np
import pandas as pd

S, M = 10, 20                                   # pixels per metre, margin
W, H = int(105 * S) + 2 * M, int(68 * S) + 2 * M
TEAM_COL = {0: (235, 140, 40), 1: (50, 50, 230), -1: (190, 190, 190)}   # BGR


def P(x, y):
    return int(M + x * S), int(M + y * S)


def base_pitch():
    img = np.full((H, W, 3), (62, 122, 62), np.uint8)
    wh = (255, 255, 255)
    cv2.rectangle(img, P(0, 0), P(105, 68), wh, 2)
    cv2.line(img, P(52.5, 0), P(52.5, 68), wh, 2)
    cv2.circle(img, P(52.5, 34), int(9.15 * S), wh, 2)
    cv2.circle(img, P(52.5, 34), 3, wh, -1)
    for x0, x1 in ((0, 16.5), (88.5, 105)):
        cv2.rectangle(img, P(x0, 34 - 20.16), P(x1, 34 + 20.16), wh, 2)
    for x0, x1 in ((0, 5.5), (99.5, 105)):
        cv2.rectangle(img, P(x0, 34 - 9.16), P(x1, 34 + 9.16), wh, 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--summary", default=None, help="player_summary.csv; only these ids are drawn")
    ap.add_argument("--out", default="radar.mp4")
    ap.add_argument("--trail", type=int, default=15)
    args = ap.parse_args()

    df = pd.read_csv(args.tracks)
    fps = json.load(open(args.tracks.replace(".csv", "_meta.json"))).get("fps", 25)
    team = defaultdict(lambda: -1)
    if args.summary:
        sm = pd.read_csv(args.summary)
        keep = set(sm["id"])
        team.update(dict(zip(sm["id"], sm["team"])))
        df = df[df["id"].isin(keep)]
    df = df[df.x.between(-3, 108) & df.y.between(-3, 71)]
    if df.empty:
        raise SystemExit("Nothing to draw (no tracked players inside the pitch)")

    base = base_pitch()
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    trails = defaultdict(lambda: deque(maxlen=args.trail))
    for f, g in df.groupby("frame"):
        img = base.copy()
        for r in g.itertuples():
            trails[r.id].append(P(r.x, r.y))
        for r in g.itertuples():
            col = TEAM_COL.get(int(team[r.id]), TEAM_COL[-1])
            pts = np.array(trails[r.id], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, col, 2)
            cv2.circle(img, P(r.x, r.y), 8, col, -1)
            cv2.circle(img, P(r.x, r.y), 8, (255, 255, 255), 1)
            cv2.putText(img, str(r.id), (P(r.x, r.y)[0] + 10, P(r.x, r.y)[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, f"frame {f}   t = {f / fps:.1f}s", (M + 5, M - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(img)
    vw.release()
    print(f"Saved {args.out}  ({df.frame.nunique()} frames, {df.id.nunique()} players)")


if __name__ == "__main__":
    main()
