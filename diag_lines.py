"""
Diagnostic: how many usable pitch lines does each frame have?
Put in the same folder as homography_per_frame.py.

    python diag_lines.py --labels SoccerNet\\SN-GSR-2025\\valid\\SNGS-021\\Labels-GameState.json
"""
import argparse
from collections import Counter

import homography_per_frame as h

ap = argparse.ArgumentParser()
ap.add_argument("--labels", required=True)
args = ap.parse_args()

lines, people, w, hgt, n = h.load(args.labels)
print(f"frames total: {n}")
print(f"frames with pitch-line labels: {len(lines)}")
print(f"frames with player labels:     {len(people)}")
print(f"frames with both:              {len(set(lines) & set(people))}")

all_names = Counter()
fitted_names = Counter()
nx, ny, ok4 = Counter(), Counter(), 0
for f, L in lines.items():
    all_names.update(k for k, v in L.items() if len(v) >= 2)
    fit = h.fit_lines(L, w, hgt)
    fitted_names.update(fit.keys())
    xs = sum(1 for k in fit if h.PITCH_LINES[k][0] == "x")
    ys = sum(1 for k in fit if h.PITCH_LINES[k][0] == "y")
    nx[xs] += 1
    ny[ys] += 1
    if xs >= 2 and ys >= 2:
        ok4 += 1

print("\nline names present in labels (frames):")
for k, v in all_names.most_common():
    print(f"  {k:28s} {v}")
print("\nstraight lines that survived fitting (frames):")
for k, v in fitted_names.most_common():
    print(f"  {k:28s} {v}")
print("\nframes by number of usable x-type lines:", sorted(nx.items()))
print("frames by number of usable y-type lines:", sorted(ny.items()))
print(f"frames with >=2 x-lines AND >=2 y-lines (what my method needs): {ok4}")
f0 = min(lines) if lines else None
if f0 is not None:
    print(f"\nframe {f0} raw lines -> point counts:", {k: len(v) for k, v in lines[f0].items()})
