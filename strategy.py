"""
Step 9: Turn tracking data into a game plan.

For each team this script
  1. measures its tactical shape from the pitch-plane tracks (length, width, line height,
     gaps between lines, share of pitch space controlled, pressure on the opponent),
  2. compares it with reference ranges and writes concrete recommendations,
  3. re-plays the clip with the recommended changes applied to the real player positions
     ("what-if") and re-measures the shape,
  4. converts the before / after shape into an estimated win probability.

Usage:
    python strategy.py --out-dir outputs/SNGS-021

Writes  <out-dir>/results/strategy_report.json  and  strategy_team{0,1}.png.

IMPORTANT - what the win probability is (and is not)
  There is no match-outcome data in a single tracked clip, so the model cannot be trained on
  results. It is a transparent, assumption-based index: each tactical measure is scored 0-1
  against a reference range, the scores are combined with fixed weights, and the difference
  between the two teams goes through a logistic curve. The reference ranges, weights and the
  steepness K below are ASSUMPTIONS (common coaching rules of thumb), not fitted values.
  Read the result as "how much better does the shape look" - not as a forecast of a real match.
  To make it a real model, fit the weights on historical match data (future work).
"""
import argparse
import datetime
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PITCH_L, PITCH_W = 105.0, 68.0

# ------------------------------------------------------------------ assumptions (editable)
BANDS = {                      # reference ranges in metres  (low, high, tolerance for score decay)
    "length": (30.0, 42.0, 15.0),        # deepest -> highest outfield player
    "width": (45.0, 58.0, 15.0),         # touchline to touchline spread
    "line_height": (30.0, 45.0, 20.0),   # distance of the back line from own goal line
    "line_gap": (8.0, 15.0, 12.0),       # average distance between defence-midfield-attack lines
}
PRESS_BEST, PRESS_WORST = 4.0, 13.0      # metres from an opponent to the nearest of our players
CONTROL_LO, CONTROL_HI = 0.30, 0.70      # pitch-control share that maps to score 0 and 1
WEIGHTS = {"control": 0.30, "pressure": 0.20, "length": 0.15, "line_gap": 0.15,
           "width": 0.10, "line_height": 0.10}
K = 4.0                                  # steepness of the logistic curve
K_RANGE = (2.0, 6.0)                     # used for the uncertainty range
MIN_PLAYERS = 7                          # per team in a frame, otherwise the frame is skipped
MAX_SHIFT_M, LEN_FACTOR_MIN, WID_FACTOR = 10.0, 0.80, (0.85, 1.15)

LABEL = {"length": "Team length", "width": "Team width", "line_height": "Back-line height",
         "line_gap": "Gap between lines", "control": "Pitch control", "pressure": "Pressure on opponent"}


# ------------------------------------------------------------------ geometry helpers
def depth_of(x, d):
    """Distance from the team's own goal line along the pitch (d = +1 if it attacks towards +x)."""
    return x if d > 0 else PITCH_L - x


def from_depth(dep, d):
    return dep if d > 0 else PITCH_L - dep


def outfield_mask(dep):
    """True for outfield players: the deepest player is treated as the keeper if he is near the goal line."""
    m = np.ones(len(dep), bool)
    if len(dep) >= 8 and dep.min() < 14:
        m[np.argmin(dep)] = False
    return m


def frame_metrics(PT, PO, d):
    """PT, PO: (n,2) arrays of x,y for our team / the opponent. Returns a dict of measures."""
    depT, yT = depth_of(PT[:, 0], d), PT[:, 1]
    mT = outfield_mask(depT)
    dO = -d
    depO = depth_of(PO[:, 0], dO)
    mO = outfield_mask(depO)
    od = np.sort(depT[mT])
    out = {"length": float(od[-1] - od[0]), "width": float(yT[mT].max() - yT[mT].min())}
    if len(od) >= 8:
        out["line_height"] = float(od[:4].mean())
        thirds = np.array_split(od, 3)
        out["line_gap"] = float(((thirds[1].mean() - thirds[0].mean()) + (thirds[2].mean() - thirds[1].mean())) / 2)
    # pitch control on a 5 m grid: which team has the nearest player
    gx, gy = np.meshgrid(np.arange(2.5, PITCH_L, 5.0), np.arange(2.5, PITCH_W, 5.0))
    G = np.c_[gx.ravel(), gy.ravel()]
    dT = np.min(np.linalg.norm(G[:, None, :] - PT[None, :, :], axis=2), axis=1)
    dOo = np.min(np.linalg.norm(G[:, None, :] - PO[None, :, :], axis=2), axis=1)
    out["control"] = float(np.mean(dT < dOo))
    nearest = np.min(np.linalg.norm(PO[mO][:, None, :] - PT[None, :, :], axis=2), axis=1)
    out["pressure"] = float(nearest.mean())
    return out


def band_score(v, key):
    lo, hi, tol = BANDS[key]
    dist = 0.0 if lo <= v <= hi else (lo - v if v < lo else v - hi)
    return float(max(0.0, 1.0 - dist / tol))


def scores_from(m):
    s = {"control": float(np.clip((m["control"] - CONTROL_LO) / (CONTROL_HI - CONTROL_LO), 0, 1)),
         "pressure": float(np.clip((PRESS_WORST - m["pressure"]) / (PRESS_WORST - PRESS_BEST), 0, 1))}
    for k in ("length", "width", "line_height", "line_gap"):
        s[k] = band_score(m[k], k) if k in m else 0.5      # unknown -> neutral
    return s


def tdi(scores):
    return float(sum(WEIGHTS[k] * scores[k] for k in WEIGHTS))


def win_prob(own, opp, k=K):
    return float(1.0 / (1.0 + np.exp(-k * (own - opp))))


def average(frames, d, which="T"):
    """Mean of the per-frame measures over all frames, for our team (T) or for the opponent (O)."""
    rows = []
    for PT, PO in frames:
        rows.append(frame_metrics(PT, PO, d) if which == "T" else frame_metrics(PO, PT, -d))
    keys = set().union(*[r.keys() for r in rows])
    return {k: float(np.mean([r[k] for r in rows if k in r])) for k in keys}


# ------------------------------------------------------------------ what-if transforms
def make_stage(kind, frames, d):
    """Work out the change needed for one recommendation, or None if the measure is already fine."""
    m = average(frames, d)
    if kind in ("length", "width") and kind not in m:
        return None
    if kind == "line_height" and "line_height" not in m:
        return None
    lo, hi, _ = BANDS[kind]
    v = m[kind]
    if lo <= v <= hi or (kind == "length" and v < lo):   # a very compact team is not a problem
        return None
    target = hi if v > hi else lo
    if kind == "length":
        f = max(LEN_FACTOR_MIN, target / v)
        return {"kind": kind, "factor": f, "before": v, "target": target}
    if kind == "width":
        f = float(np.clip(target / v, *WID_FACTOR))
        return {"kind": kind, "factor": f, "before": v, "target": target}
    shift = float(np.clip(target - v, -MAX_SHIFT_M, MAX_SHIFT_M))
    return {"kind": kind, "shift": shift, "before": v, "target": target}


def apply_stage(PT, d, st):
    P = PT.copy()
    dep = depth_of(P[:, 0], d)
    m = outfield_mask(dep)
    if st["kind"] == "length":
        c = dep[m].mean()
        dep[m] = c + st["factor"] * (dep[m] - c)
    elif st["kind"] == "width":
        c = P[m, 1].mean()
        P[m, 1] = np.clip(c + st["factor"] * (P[m, 1] - c), 1, PITCH_W - 1)
    elif st["kind"] == "line_height":
        dep[m] = np.clip(dep[m] + st["shift"], 2, PITCH_L - 2)
    P[:, 0] = from_depth(dep, d)
    return P


def apply_all(frames, d, stages):
    out = frames
    for st in stages:
        out = [(apply_stage(PT, d, st), PO) for PT, PO in out]
    return out


def evaluate(frames, d):
    own, opp = scores_from(average(frames, d, "T")), scores_from(average(frames, d, "O"))
    return own, opp, win_prob(tdi(own), tdi(opp))


# ------------------------------------------------------------------ text for recommendations
def stage_text(st):
    k, v, t = st["kind"], st["before"], st["target"]
    lo, hi, _ = BANDS[k]
    if k == "length":
        return ("Team is too stretched between its lines",
                f"The distance from the deepest to the highest outfield player averages {v:.0f} m "
                f"(reference {lo:.0f}-{hi:.0f} m). Big gaps let the opponent play through the middle.",
                f"Keep the block compact: the forwards drop and the defence steps up together, so the team "
                f"stays within about {t:.0f} m from back to front.")
    if k == "width":
        if v > hi:
            return ("Team is stretched too wide",
                    f"Lateral spread averages {v:.0f} m (reference {lo:.0f}-{hi:.0f} m); the gaps between "
                    f"players are easy to exploit.",
                    f"Narrow the block towards {t:.0f} m and let the wide players tuck in when the ball is on the other side.")
        return ("Team is too narrow",
                f"Lateral spread averages {v:.0f} m (reference {lo:.0f}-{hi:.0f} m); the wings are left open.",
                f"Use the full width: wide players hold the touchline to stretch the opponent towards {t:.0f} m.")
    if v < lo:
        return ("Defensive line sits too deep",
                f"The back line averages {v:.0f} m from your own goal (reference {lo:.0f}-{hi:.0f} m), "
                f"which hands the opponent territory.",
                f"Step the line up by about {abs(st['shift']):.0f} m as a unit, staying compact behind the press.")
    return ("Defensive line sits very high",
            f"The back line averages {v:.0f} m from your own goal (reference {lo:.0f}-{hi:.0f} m), "
            f"leaving a lot of space behind it.",
            f"Drop the line by about {abs(st['shift']):.0f} m, or add pressure on the ball so the line can stay high safely.")


# ------------------------------------------------------------------ player-level notes
def player_notes(tr, summ, team, fps, d):
    notes = []
    ids = summ[(summ.team == team) & (summ.seconds >= 8)]
    med_depth = tr[tr.team == team].groupby("id").x.median().map(lambda x: depth_of(x, d))
    ids = ids[~ids.id.map(med_depth).lt(14)]            # keepers stay near their own goal line: not compared
    if len(ids) < 3:
        return notes
    med = ids.avg_speed_kmh.median()
    for r in ids.sort_values("avg_speed_kmh").head(2).itertuples():
        if r.avg_speed_kmh < 0.75 * med:
            notes.append({"title": f"Low work rate: track #{r.id}",
                          "detail": f"Average speed {r.avg_speed_kmh:.1f} km/h against a team median of {med:.1f} km/h. "
                                    f"Ask for more recovery runs and more movement off the ball."})
    # two players living in the same zone at the same time
    grids, frames_of = {}, {}
    for r in ids.itertuples():
        g = tr[tr.id == r.id]
        H, _, _ = np.histogram2d(g.x, g.y, bins=(21, 14), range=[[0, PITCH_L], [0, PITCH_W]])
        grids[r.id] = H / max(H.sum(), 1)
        frames_of[r.id] = set(g.frame)
    pairs = []
    keys = list(grids)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            both = len(frames_of[a] & frames_of[b]) / max(1, min(len(frames_of[a]), len(frames_of[b])))
            if both < 0.6:                     # sequential fragments of one player, not two players
                continue
            pairs.append((float(np.minimum(grids[a], grids[b]).sum()), a, b))
    for ov, a, b in sorted(pairs, reverse=True)[:2]:
        if ov > 0.55:
            notes.append({"title": f"Overlapping zones: tracks #{a} and #{b}",
                          "detail": f"They occupy the same area {ov * 100:.0f}% of the time while on the pitch together. "
                                    f"Give them different jobs (one holds the width, one makes the run inside)."})
    return notes


# ------------------------------------------------------------------ picture
def draw_plan(path, PT, PO, PT2, d, title):
    from analyze import draw_pitch
    fig, ax = plt.subplots(figsize=(10.5, 6.8))
    draw_pitch(ax, bg="#1f5130")
    ax.scatter(PO[:, 0], PO[:, 1], s=140, c="#8a97a8", edgecolors="white", linewidths=1.2, zorder=3, label="Opponent")
    ax.scatter(PT[:, 0], PT[:, 1], s=170, c="#3a8fd6", edgecolors="white", linewidths=1.4, zorder=4, label="Now")
    moved = np.linalg.norm(PT2 - PT, axis=1) > 0.5
    for (x0, y0), (x1, y1) in zip(PT[moved], PT2[moved]):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color="#ffd166", lw=1.8), zorder=5)
    ax.scatter(PT2[moved, 0], PT2[moved, 1], s=170, facecolors="none", edgecolors="#ffd166",
               linewidths=2, zorder=5, label="Recommended")
    ax.annotate("", xy=(PITCH_L / 2 + 14 * d, -0.6), xytext=(PITCH_L / 2 - 14 * d, -0.6),
                arrowprops=dict(arrowstyle="-|>", color="white", lw=2))
    ax.legend(loc="lower center", ncol=3, frameon=False, labelcolor="white", bbox_to_anchor=(0.5, -0.02))
    ax.set_title(title, color="#1B2430")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ main
def build_frames(tr, team, step, minp=MIN_PLAYERS):
    """List of (our_xy, opp_xy) for frames where both teams have enough tracked players."""
    frames, labels = [], []
    for f, g in tr.groupby("frame"):
        if f % step:
            continue
        a, b = g[g.team == team], g[g.team == 1 - team]
        if len(a) >= minp and len(b) >= minp:
            frames.append((a[["x", "y"]].to_numpy(float), b[["x", "y"]].to_numpy(float)))
            labels.append(f)
    return frames, labels


def priority(pts):
    return "High" if pts >= 3 else "Medium" if pts >= 1 else "Low"


def team_report(tr, summ, team, d, fps, step, outdir):
    frames, labels = build_frames(tr, team, step)
    minp = MIN_PLAYERS
    if len(frames) < 30:     # broadcast camera often shows only part of the pitch: relax the player count
        f2, l2 = build_frames(tr, team, step, 5)
        if len(f2) > len(frames):
            frames, labels, minp = f2, l2, 5
    seconds = len(frames) * step / fps
    rep = {"team": team, "attack_direction": "+x" if d > 0 else "-x",
           "confidence": {"frames_used": len(frames), "seconds_used": round(seconds, 1),
                          "level": "Low" if seconds < 60 else "Medium" if seconds < 600 else "Higher",
                          "min_players_per_team": minp,
                          "note": "Based on a short clip. Treat the plan as a starting point, not a verdict."
                                  + (" Many frames show only part of the pitch (fewer than 7 players per team tracked), "
                                     "so length and width may read smaller than they really are." if minp < MIN_PLAYERS else "")}}
    if len(frames) < 10:
        rep["error"] = "Too few frames with enough tracked players in both teams to measure team shape."
        return rep

    m0 = average(frames, d)
    own0, opp0, p0 = evaluate(frames, d)
    rep["metrics"] = {k: round(v, 2) for k, v in m0.items()}
    rep["scores_before"] = {k: round(v, 3) for k, v in own0.items()}
    rep["opponent_scores"] = {k: round(v, 3) for k, v in opp0.items()}

    # combined plan, built stage by stage on the already-changed frames
    stages, cur = [], frames
    for kind in ("length", "width", "line_height"):
        st = make_stage(kind, cur, d)
        if st:
            stages.append(st)
            cur = apply_all(cur, d, [st])
    own1, opp1, p1 = evaluate(cur, d)
    rep["metrics_after"] = {k: round(v, 2) for k, v in average(cur, d).items()}
    rep["scores_after"] = {k: round(v, 3) for k, v in own1.items()}

    lo_k, hi_k = K_RANGE
    ups = []
    for k in (lo_k, hi_k):
        ups.append(win_prob(tdi(own1), tdi(opp1), k) - win_prob(tdi(own0), tdi(opp0), k))
    rep["win_probability"] = {"before": round(p0, 4), "after": round(p1, 4), "uplift": round(p1 - p0, 4),
                              "uplift_range": [round(min(ups), 4), round(max(ups), 4)],
                              "k": K, "k_range": list(K_RANGE)}
    rep["weights"] = WEIGHTS

    recs = []
    for st in stages:
        alone_st = make_stage(st["kind"], frames, d)
        eff = (evaluate(apply_all(frames, d, [alone_st]), d)[2] - p0) if alone_st else (p1 - p0)
        title, obs, act = stage_text(st)
        recs.append({"id": st["kind"], "category": "Shape", "title": title, "observation": obs, "action": act,
                     "effect_pts": round(eff * 100, 1), "priority": priority(eff * 100)})
    if own0["pressure"] < 0.5:
        recs.append({"id": "pressure", "category": "Pressing", "title": "Press tighter as a unit",
                     "observation": f"Opponent players have on average {m0['pressure']:.1f} m to the nearest of your "
                                    f"players (a pressing team would be nearer {PRESS_BEST + 3:.0f} m).",
                     "action": "Agree pressing triggers (a bad touch, a backward pass) and move the nearest three "
                               "players together to close the passing lanes.",
                     "effect_pts": None, "priority": "Medium"})
    if m0["control"] < 0.45:
        recs.append({"id": "control", "category": "Space", "title": "Win more of the pitch",
                     "observation": f"Your team is nearest to {m0['control'] * 100:.0f}% of the pitch area; the "
                                    f"opponent owns the rest.",
                     "action": "Gain territory by moving the whole block up together rather than only the front players.",
                     "effect_pts": None, "priority": "Medium"})
    recs.sort(key=lambda r: -(r["effect_pts"] if r["effect_pts"] is not None else 0.5))
    rep["recommendations"] = recs
    if not recs:
        rep["summary"] = "The team shape is inside all reference ranges; no change recommended from this clip."
    rep["player_notes"] = player_notes(tr, summ, team, fps, d)

    # picture of the busiest frame
    idx = int(np.argmax([len(a) + len(b) for a, b in frames]))
    PT, PO = frames[idx]
    PT2 = apply_all([frames[idx]], d, stages)[0][0] if stages else PT
    img = f"strategy_team{team}.png"
    draw_plan(os.path.join(outdir, img), PT, PO, PT2, d,
              f"Team {team}: current positions vs recommended shape (at {labels[idx] / fps:.1f} s)")
    rep["image"] = img
    return rep


def drop_non_players(tr):
    """Remove tracks whose median shirt colour is far from the rest of their team (referees, officials)."""
    if not {"cr", "cg", "cb"} <= set(tr.columns):
        return tr, []
    col = tr.groupby("id")[["cr", "cg", "cb"]].median()
    team = tr.groupby("id")["team"].first()
    bad = []
    for t in (0, 1):
        c = col[team == t]
        if len(c) < 4:
            continue
        dist = np.linalg.norm(c.values - np.median(c.values, axis=0), axis=1)
        limit = max(60.0, 3 * np.median(dist))
        bad += list(c.index[dist > limit])
    return tr[~tr.id.isin(bad)], bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="outputs/<sequence> folder written by run_pipeline.py")
    ap.add_argument("--team0-attacks", choices=["auto", "right", "left"], default="auto",
                    help="direction team 0 attacks in the clip (auto = guessed from where it stands)")
    ap.add_argument("--step", type=int, default=5, help="use every Nth frame")
    args = ap.parse_args()

    resdir = os.path.join(args.out_dir, "results")
    tr = pd.read_csv(os.path.join(args.out_dir, "tracks_yolo.csv"))
    summ = pd.read_csv(os.path.join(resdir, "player_summary.csv"))
    fps = json.load(open(os.path.join(args.out_dir, "tracks_yolo_meta.json")))["fps"]
    team_of = summ.set_index("id")["team"].to_dict()
    tr["team"] = tr["id"].map(team_of)
    tr = tr[tr.team.isin([0, 1]) & tr.x.between(-3, PITCH_L + 3) & tr.y.between(-3, PITCH_W + 3)].copy()
    tr["team"] = tr["team"].astype(int)
    tr, dropped = drop_non_players(tr)
    summ = summ[~summ.id.isin(dropped)]
    if dropped:
        print(f"Ignored {len(dropped)} track(s) whose shirt colour does not match either team (referees etc.): {sorted(dropped)}")

    if args.team0_attacks == "auto":
        mx0, mx1 = tr[tr.team == 0].x.mean(), tr[tr.team == 1].x.mean()
        d0 = 1 if mx0 < mx1 else -1          # the team standing nearer x=0 defends that goal
    else:
        d0 = 1 if args.team0_attacks == "right" else -1
    dirs = {0: d0, 1: -d0}

    report = {"sequence": os.path.basename(os.path.normpath(args.out_dir)),
              "generated": datetime.datetime.now().isoformat(timespec="seconds"),
              "disclaimer": ("The win probability is an assumption-based estimate computed from team shape, not a trained "
                             "forecast. Reference ranges and weights are adjustable rules of thumb. Use it to compare "
                             "'before' and 'after', not to predict a real match."),
              "teams": {}}
    for t in (0, 1):
        report["teams"][str(t)] = team_report(tr, summ, t, dirs[t], fps, args.step, resdir)
    path = os.path.join(resdir, "strategy_report.json")
    json.dump(report, open(path, "w"), indent=1)
    for t, r in report["teams"].items():
        wp = r.get("win_probability")
        print(f"Team {t}: " + (f"{len(r['recommendations'])} recommendations, win probability "
                               f"{wp['before'] * 100:.0f}% -> {wp['after'] * 100:.0f}%" if wp else r.get("error", "no result")))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
