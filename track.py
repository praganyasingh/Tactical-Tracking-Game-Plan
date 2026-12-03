"""
Step 2: Detect + track players, project feet to pitch coordinates.

Usage:
    python track.py --video clip.mp4 --homography homography.json --out tracks.csv --annotate out.mp4
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from ultralytics import YOLO


def torso_color(frame, box):
    """Mean RGB of the upper-body crop (used later for team clustering)."""
    x1, y1, x2, y2 = map(int, box)
    h, w = y2 - y1, x2 - x1
    crop = frame[y1 + int(0.2 * h): y1 + int(0.5 * h), x1 + int(0.25 * w): x2 - int(0.25 * w)]
    if crop.size == 0:
        return (0, 0, 0)
    b, g, r = crop.reshape(-1, 3).mean(axis=0)
    return (r, g, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--homography", required=True)
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--tracker", default="bytetrack.yaml", help="bytetrack.yaml or botsort.yaml")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--out", default="tracks.csv")
    ap.add_argument("--annotate", default=None, help="optional annotated video path")
    args = ap.parse_args()

    H = np.array(json.load(open(args.homography))["H"], dtype=np.float64)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()

    writer = None
    if args.annotate:
        writer = cv2.VideoWriter(args.annotate, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    model = YOLO(args.model)
    stream = model.track(source=args.video, classes=[0],  # class 0 = person
                         persist=True, tracker=args.tracker, conf=args.conf,
                         imgsz=args.imgsz, stream=True, verbose=False)

    rows = []
    for fi, r in enumerate(tqdm(stream, total=total)):
        frame = r.orig_img
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().numpy()
            # foot point = bottom-centre of the box (it lies on the ground plane)
            feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
            pitch = cv2.perspectiveTransform(
                feet.reshape(-1, 1, 2).astype(np.float64), H).reshape(-1, 2)

            for box, tid, f, p in zip(boxes, ids, feet, pitch):
                cr, cg, cb = torso_color(frame, box)
                rows.append(dict(frame=fi, t=fi / fps, id=int(tid),
                                 px=f[0], py=f[1], x=p[0], y=p[1],
                                 cr=cr, cg=cg, cb=cb))
                if writer is not None:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"#{tid}", (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if writer is not None:
            writer.write(frame)

    if writer is not None:
        writer.release()

    df = pd.DataFrame(rows)
    df.attrs["fps"] = fps
    df.to_csv(args.out, index=False)
    with open(args.out.replace(".csv", "_meta.json"), "w") as f:
        json.dump({"fps": fps}, f)
    print(f"Saved {len(df)} rows, {df['id'].nunique()} track IDs -> {args.out}")


if __name__ == "__main__":
    main()
