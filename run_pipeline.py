"""
Run the whole project on one SoccerNet-GSR sequence with a single command.

    python run_pipeline.py --seq-root SoccerNet\\SN-GSR-2025\\valid --name SNGS-021

Steps (each skipped if its output already exists; use --force to redo):
  1 frames -> clip.mp4          5 YOLO tracking + projection -> tracks_yolo.csv, annotated.mp4
  2 per-frame homography        6 heatmaps / speeds / summary  -> results/
  3 clean + fill homographies   7 top-down radar video
  4 homography speed check      8 evaluation vs ground truth
  9 game plan (strategy.py)     -> results/strategy_report.json
Everything lands in  <out-root>/<name>/ , which the dashboard (app.py) reads.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def sc(name):
    return os.path.join(HERE, name)


def step(title, cmd, log=None, live=False, fatal=True):
    print(f"\n=== {title} ===", flush=True)
    t0 = time.time()
    if live:                                   # let the progress bar show
        rc = subprocess.run(cmd, cwd=HERE).returncode
    else:
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        rc = p.returncode
        if log:
            with open(log, "w", encoding="utf-8") as fh:
                fh.write(p.stdout or "")
        if p.stdout:
            print(p.stdout.strip()[-1800:])
        if rc != 0:
            print((p.stderr or "").strip()[-1800:])
    if rc != 0:
        if fatal:
            sys.exit(f"\nStep failed: {title} (exit code {rc})")
        print(f"[warning] {title} failed (exit {rc}) - continuing")
        return False
    print(f"[done in {time.time() - t0:.0f}s]")
    return True


def to_h264(src, dst):
    """Browsers can't play OpenCV's mp4v; re-encode with the ffmpeg bundled in imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        print("[note] imageio-ffmpeg not installed: dashboard video will not play in the browser "
              "(pip install imageio-ffmpeg)")
        return False
    rc = subprocess.run([exe, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264",
                         "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23", dst]).returncode
    return rc == 0 and os.path.exists(dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq-root", required=True, help="folder holding the sequence folders, e.g. SoccerNet\\SN-GSR-2025\\valid")
    ap.add_argument("--name", required=True, help="sequence folder name, e.g. SNGS-021")
    ap.add_argument("--out-root", default="outputs")
    ap.add_argument("--model", default="yolov8m.pt")
    ap.add_argument("--tracker", default="botsort.yaml")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--smooth-window", type=int, default=35)
    ap.add_argument("--min-seconds", type=float, default=3.0, help="drop tracks shorter than this")
    ap.add_argument("--min-frames", type=int, default=50, help="shortest segment used in the speed checks")
    ap.add_argument("--skip-eval", action="store_true", help="skip the ground-truth evaluation steps")
    ap.add_argument("--force", action="store_true", help="redo steps even if outputs exist")
    args = ap.parse_args()

    needed = ["frames_to_video.py", "homography_per_frame.py", "refine_homographies.py", "validate_speeds.py",
              "track_project.py", "analyze.py", "make_radar.py", "evaluate_yolo.py", "strategy.py"]
    missing = [n for n in needed if not os.path.exists(sc(n))]
    if missing:
        sys.exit("These scripts must be in the same folder as run_pipeline.py, but were not found:\n  "
                 + "\n  ".join(missing) + f"\nFolder checked: {HERE}\n"
                 "(If a file looks present, check it isn't named something like 'name.py.txt'.)")

    seq = os.path.join(args.seq_root, args.name)
    labels = os.path.join(seq, "Labels-GameState.json")
    if not os.path.isdir(os.path.join(seq, "img1")) or not os.path.exists(labels):
        sys.exit(f"Not a SoccerNet-GSR sequence folder (need img1/ and Labels-GameState.json): {seq}")
    out = os.path.join(args.out_root, args.name)
    os.makedirs(out, exist_ok=True)
    f = lambda n: os.path.join(out, n)
    todo = lambda *names: args.force or not all(os.path.exists(f(n)) for n in names)
    t_start = time.time()

    if todo("clip.mp4"):
        step("1/9  frames -> video", [PY, sc("frames_to_video.py"), "--seq", seq, "--out", f("clip.mp4")])
    if todo("homographies.json"):
        step("2/9  per-frame homography from pitch lines",
             [PY, sc("homography_per_frame.py"), "--labels", labels, "--out", f("homographies.json")],
             log=f("homography_report.txt"))
    if todo("homographies_clean.json"):
        step("3/9  clean homographies (reject outliers, fill short gaps)",
             [PY, sc("refine_homographies.py"), "--labels", labels, "--homographies", f("homographies.json"),
              "--out", f("homographies_clean.json")], log=f("homography_clean_report.txt"))
    if not args.skip_eval and todo("speed_validation.txt"):
        step("4/9  homography accuracy for speeds (uses ground truth)",
             [PY, sc("validate_speeds.py"), "--labels", labels, "--homographies", f("homographies_clean.json"),
              "--min-frames", str(args.min_frames)], log=f("speed_validation.txt"), fatal=False)
    if todo("tracks_yolo.csv", "annotated.mp4"):
        step("5/9  YOLO tracking + projection to the pitch",
             [PY, sc("track_project.py"), "--video", f("clip.mp4"), "--homographies", f("homographies_clean.json"),
              "--model", args.model, "--tracker", args.tracker, "--imgsz", str(args.imgsz),
              "--out", f("tracks_yolo.csv"), "--annotate", f("annotated.mp4")], live=True)
    if todo(os.path.join("results", "player_summary.csv")):
        step("6/9  heatmaps, speed profiles, summary",
             [PY, sc("analyze.py"), "--tracks", f("tracks_yolo.csv"), "--outdir", f("results"),
              "--smooth-window", str(args.smooth_window), "--min-seconds", str(args.min_seconds)])
    if todo("radar.mp4"):
        step("7/9  top-down radar video",
             [PY, sc("make_radar.py"), "--tracks", f("tracks_yolo.csv"),
              "--summary", f(os.path.join("results", "player_summary.csv")), "--out", f("radar.mp4")], fatal=False)
    if not args.skip_eval and todo("evaluation.txt"):
        step("8/9  evaluation vs ground truth",
             [PY, sc("evaluate_yolo.py"), "--labels", labels, "--tracks", f("tracks_yolo.csv"),
              "--win", str(args.smooth_window), "--min-frames", str(args.min_frames)],
             log=f("evaluation.txt"), fatal=False)

    if todo(os.path.join("results", "strategy_report.json")):
        step("9/9  game plan: recommendations + win-probability what-if",
             [PY, sc("strategy.py"), "--out-dir", out], fatal=False)

    for name in ("annotated", "radar"):
        if os.path.exists(f(name + ".mp4")) and (args.force or not os.path.exists(f(name + "_h264.mp4"))):
            to_h264(f(name + ".mp4"), f(name + "_h264.mp4"))

    json.dump({"args": vars(args), "seconds": round(time.time() - t_start)}, open(f("run_info.json"), "w"), indent=1)
    print(f"\nAll done in {time.time() - t_start:.0f}s -> {out}")
    summ = f(os.path.join("results", "player_summary.csv"))
    if os.path.exists(summ):
        import pandas as pd
        d = pd.read_csv(summ)
        print(f"{len(d)} tracked players | mean distance {d.distance_m.mean():.0f} m | "
              f"fastest {d.top_speed_kmh.max():.1f} km/h")
    print("Open the dashboard:   streamlit run app.py")


if __name__ == "__main__":
    main()
