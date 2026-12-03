import argparse
import configparser
import glob
import os

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--seq", required=True)
ap.add_argument("--out", default="clip.mp4")
args = ap.parse_args()

frames = sorted(glob.glob(os.path.join(args.seq, "img1", "*.jpg")))
if not frames:
    raise SystemExit(f"No jpg frames found in {args.seq}\\img1 - check folder layout")

fps = 25
ini = os.path.join(args.seq, "seqinfo.ini")
if os.path.exists(ini):
    cp = configparser.ConfigParser()
    cp.read(ini)
    try:
        fps = int(float(cp["Sequence"]["frameRate"]))
    except Exception:
        pass

h, w = cv2.imread(frames[0]).shape[:2]
vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
for f in frames:
    vw.write(cv2.imread(f))
vw.release()
print(f"{len(frames)} frames @ {fps} fps, {w}x{h} -> {args.out}")