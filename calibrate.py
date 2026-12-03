"""
Step 1: Homography calibration.
Click >=4 known pitch landmarks on the first frame, type each one's real-world
(x, y) in metres (pitch template: 105 x 68, origin = top-left corner).

Usage:
    python calibrate.py --video clip.mp4 --out homography.json
"""
import argparse
import json

import cv2
import numpy as np

clicks = []


def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        clicks.append((x, y))
        cv2.circle(param, (x, y), 6, (0, 0, 255), -1)
        cv2.putText(param, str(len(clicks)), (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow("calibrate", param)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="homography.json")
    ap.add_argument("--frame", type=int, default=0, help="frame index to calibrate on")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Could not read frame")

    canvas = frame.copy()
    cv2.imshow("calibrate", canvas)
    cv2.setMouseCallback("calibrate", on_mouse, canvas)
    print("Click landmarks in order (min 4), then press any key.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    if len(clicks) < 4:
        raise SystemExit("Need at least 4 points")

    pitch_pts = []
    for i, c in enumerate(clicks, 1):
        x, y = map(float, input(f"Point {i} {c} -> pitch x,y in metres (e.g. 16.5,13.85): ").split(","))
        pitch_pts.append((x, y))

    src = np.array(clicks, dtype=np.float32)
    dst = np.array(pitch_pts, dtype=np.float32)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)

    # reprojection error sanity check
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst, axis=1)
    print(f"Reprojection error (m): mean={err.mean():.2f}, max={err.max():.2f}")

    json.dump({"H": H.tolist(), "pitch": [105, 68]}, open(args.out, "w"))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
