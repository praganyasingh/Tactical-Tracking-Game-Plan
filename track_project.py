"""
Run YOLO + tracker on the clip and project every detection to the pitch using
that frame's homography. Writes tracks_yolo.csv in the format analyze.py expects.

Only frames with a trustworthy homography (status 'good') are used; processing
starts at the first such frame so the uncovered start of the clip is skipped.

Usage:
    python track_project.py --video clip.mp4 --homographies homographies_clean.json ^
        --out tracks_yolo.csv --annotate annotated.mp4
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def torso_color(frame, box):
    """Median RGB of the upper-body crop (used for team clustering in analyze.py)."""
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = y2 - y1, x2 - x1
    crop = frame[max(y1 + int(0.2 * h), 0): max(y1 + int(0.5 * h), 0),
                 max(x1 + int(0.25 * w), 0): max(x2 - int(0.25 * w), 0)]
    if crop.size == 0:
        return (0.0, 0.0, 0.0)
    b, g, r = np.median(crop.reshape(-1, 3), axis=0)
    return (float(r), float(g), float(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--homographies", default="homographies_clean.json")
    ap.add_argument("--model", default="yolov8m.pt", help="yolov8n.pt is faster on CPU")
    ap.add_argument("--tracker", default="botsort.yaml", help="botsort.yaml or bytetrack.yaml")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--start-frame", type=int, default=None, help="default: first frame with a good homography")
    ap.add_argument("--end-frame", type=int, default=None)
    ap.add_argument("--out", default="tracks_yolo.csv")
    ap.add_argument("--annotate", default=None, help="optional annotated video (processed frames only)")
    args = ap.parse_args()

    from ultralytics import YOLO

    hj = json.load(open(args.homographies))
    status = {int(k): v for k, v in hj["status"].items()}
    Hs = {int(k): np.array(v, np.float64) for k, v in hj["H"].items()
          if v is not None and status.get(int(k)) == "good"}
    if not Hs:
        raise SystemExit("No 'good' homographies found")

    start = args.start_frame if args.start_frame is not None else min(Hs)
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end = min(args.end_frame if args.end_frame is not None else total - 1, total - 1)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    print(f"Processing frames {start}-{end} of {total} @ {fps:.0f} fps; "
          f"{sum(1 for f in Hs if start <= f <= end)} have a good homography")

    writer = (cv2.VideoWriter(args.annotate, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
              if args.annotate else None)
    model = YOLO(args.model)

    rows = []
    for fi in tqdm(range(start, end + 1)):
        ok, frame = cap.read()
        if not ok:
            break
        r = model.track(frame, persist=True, classes=[0], tracker=args.tracker,
                        conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        # the tracker must see every frame, but only frames with a good H produce rows
        if r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.int().cpu().numpy()
            if fi in Hs:
                feet = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], axis=1)
                pitch = cv2.perspectiveTransform(feet.reshape(-1, 1, 2).astype(np.float64), Hs[fi]).reshape(-1, 2)
                for box, tid, ft, p in zip(boxes, ids, feet, pitch):
                    cr, cg, cb = torso_color(frame, box)
                    rows.append(dict(frame=fi, t=fi / fps, id=int(tid), px=ft[0], py=ft[1],
                                     x=p[0] + 52.5, y=p[1] + 34.0,   # centre-origin -> top-left origin
                                     cr=cr, cg=cg, cb=cb))
            if writer is not None:
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = [int(v) for v in box]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"#{int(tid)}", (x1, max(y1 - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        if writer is not None:
            writer.write(frame)

    cap.release()
    if writer is not None:
        writer.release()
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    json.dump({"fps": fps}, open(args.out.replace(".csv", "_meta.json"), "w"))
    n_ids = df["id"].nunique() if len(df) else 0
    print(f"Saved {len(df)} rows, {n_ids} track IDs -> {args.out}")


if __name__ == "__main__":
    main()
