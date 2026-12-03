"""
Dashboard for the Tactical Tracking & Game Plan project.

    streamlit run app.py

Reads the folders written by run_pipeline.py  (outputs/<sequence>/ ).
"""
import html
import json
import os
import subprocess
import sys

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Tactical Tracking & Game Plan", page_icon="⚽", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input { font-family: 'Inter', system-ui, sans-serif !important; }
:root { --bg:#0B1220; --card:#111B2E; --card2:#16233B; --line:#233351; --text:#E6EDF7; --muted:#93A4BF;
        --accent:#2DD4BF; --amber:#F5B544; --red:#F0645C; --blue:#4C9BEA; }
.stApp { background: var(--bg); color: var(--text); }
.block-container { padding-top: 2.2rem; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #0E1626; border-right: 1px solid var(--line); }
.hero { background: linear-gradient(135deg, #12304f 0%, #0f1f38 55%, #0B1220 100%);
        border: 1px solid var(--line); border-radius: 20px; padding: 30px 34px; margin-bottom: 18px; }
.hero h1 { font-size: 34px; font-weight: 800; letter-spacing: -0.5px; margin: 0 0 6px 0; color: #fff; }
.hero p { color: var(--muted); font-size: 15px; margin: 0 0 14px 0; max-width: 760px; }
.pill { display:inline-block; padding: 4px 12px; margin: 0 8px 4px 0; border-radius: 999px; font-size: 12px;
        font-weight: 600; background: rgba(45,212,191,.12); color: var(--accent); border: 1px solid rgba(45,212,191,.35); }
.pill.amber { background: rgba(245,181,68,.12); color: var(--amber); border-color: rgba(245,181,68,.35); }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 18px 20px; height: 100%; }
.kpi .v { font-size: 30px; font-weight: 800; color: #fff; line-height: 1.1; }
.kpi .l { font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: .8px; margin-top: 6px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 20px 22px; margin-bottom: 14px; }
.card h4 { margin: 0 0 8px 0; font-size: 17px; color: #fff; }
.card p { margin: 0 0 8px 0; color: #C5D1E4; font-size: 14.5px; line-height: 1.55; }
.card .lab { font-size: 11px; font-weight: 700; letter-spacing: .9px; text-transform: uppercase; color: var(--muted); margin-top: 6px; }
.badge { float: right; padding: 3px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }
.b-High { background: rgba(240,100,92,.15); color: var(--red); border: 1px solid rgba(240,100,92,.4); }
.b-Medium { background: rgba(245,181,68,.15); color: var(--amber); border: 1px solid rgba(245,181,68,.4); }
.b-Low { background: rgba(76,155,234,.15); color: var(--blue); border: 1px solid rgba(76,155,234,.4); }
.effect { display:inline-block; margin-top: 4px; font-size: 13px; font-weight: 700; color: var(--accent); }
.wp { text-align:center; padding: 26px 20px; }
.wp .row { display:flex; align-items:center; justify-content:center; gap: 22px; }
.wp .n { font-size: 54px; font-weight: 800; line-height: 1; }
.wp .n.before { color: var(--muted); }
.wp .n.after { color: var(--accent); }
.wp .arrow { font-size: 30px; color: var(--muted); }
.wp .cap { font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: .8px; margin-top: 8px; }
.wp .up { margin-top: 14px; font-size: 18px; font-weight: 700; color: var(--accent); }
.wp .rng { font-size: 13px; color: var(--muted); margin-top: 4px; }
.track { background: #0B1220; border-radius: 999px; height: 8px; position: relative; overflow: hidden; }
.fill { height: 8px; border-radius: 999px; }
.sc { margin-bottom: 12px; }
.sc .top { display:flex; justify-content:space-between; font-size: 13px; color: #C5D1E4; margin-bottom: 5px; }
.sc .top span:last-child { color: var(--muted); }
.note { border-left: 3px solid var(--amber); background: rgba(245,181,68,.07); padding: 12px 16px; border-radius: 6px;
        color: #D9C9A5; font-size: 13.5px; line-height: 1.5; margin: 10px 0 16px 0; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { height: 44px; padding: 0 16px; border-radius: 10px 10px 0 0; font-weight: 600; color: var(--muted); }
.stTabs [aria-selected="true"] { color: #fff !important; }
h2, h3 { letter-spacing: -0.3px; }
</style>
""", unsafe_allow_html=True)


def esc(x):
    return html.escape(str(x))


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{esc(value)}</div><div class="l">{esc(label)}</div></div>',
                 unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("### ⚽ Tactical Tracker")
root = st.sidebar.text_input("Outputs folder", "outputs")
root_abs = root if os.path.isabs(root) else os.path.join(HERE, root)
seqs = sorted(d for d in (os.listdir(root_abs) if os.path.isdir(root_abs) else [])
              if os.path.exists(os.path.join(root_abs, d, "results", "player_summary.csv")))
seq = st.sidebar.selectbox("Sequence", seqs) if seqs else None
my_team = st.sidebar.radio("Your team", ["Team 0", "Team 1"], horizontal=True,
                           help="The game plan is written for this team. Teams are found from shirt colour, so "
                                "check the colour on the radar video to see which is which.")
my_team = 0 if my_team == "Team 0" else 1
st.sidebar.markdown("---")
st.sidebar.caption("Run a new sequence from the **Run pipeline** tab.")

# ------------------------------------------------------------------ hero
st.markdown(f"""
<div class="hero">
  <h1>Tactical Tracking &amp; Game Plan</h1>
  <p>Broadcast video in, coaching insight out: players are detected and tracked with YOLOv8, mapped onto a
  top-down pitch, analysed for shape, workload and space, and turned into recommendations for the next match.</p>
  <span class="pill">YOLOv8 + BoT-SORT</span><span class="pill">Per-frame homography</span>
  <span class="pill">Heatmaps &amp; speed</span><span class="pill amber">Game plan &amp; win-probability what-if</span>
</div>
""", unsafe_allow_html=True)

tab_names = ["Overview", "Game Plan", "Video & radar", "Heatmaps", "Players", "Data", "Run pipeline"]
t_over, t_plan, t_vid, t_team, t_play, t_data, t_run = st.tabs(tab_names)


def p(*parts):
    return os.path.join(root_abs, seq, *parts)


def read_text(path):
    return open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else None


def run_live(cmd, box):
    lines = []
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in proc.stdout:
        lines.append(line.rstrip())
        box.code("\n".join(lines[-25:]), language=None)
    proc.wait()
    return proc.returncode


LABEL = {"control": "Pitch control", "pressure": "Pressure on opponent", "length": "Team length",
         "line_gap": "Gaps between lines", "width": "Team width", "line_height": "Back-line height"}
FMT = {"control": lambda v: f"{v * 100:.0f}% of pitch", "pressure": lambda v: f"{v:.1f} m to nearest player",
       "length": lambda v: f"{v:.0f} m", "line_gap": lambda v: f"{v:.0f} m", "width": lambda v: f"{v:.0f} m",
       "line_height": lambda v: f"{v:.0f} m from own goal"}


def score_bar(label, before, after, detail):
    def color(v):
        return "#2DD4BF" if v >= 0.7 else "#F5B544" if v >= 0.4 else "#F0645C"
    after_html = ""
    if after is not None and abs(after - before) > 0.005:
        after_html = (f'<div class="track" style="margin-top:4px"><div class="fill" '
                      f'style="width:{after * 100:.0f}%;background:{color(after)};opacity:.55"></div></div>')
    return (f'<div class="sc"><div class="top"><span>{esc(label)}</span><span>{esc(detail)}</span></div>'
            f'<div class="track"><div class="fill" style="width:{before * 100:.0f}%;background:{color(before)}"></div></div>'
            f'{after_html}</div>')


if seq is None:
    for t in (t_over, t_plan, t_vid, t_team, t_play, t_data):
        with t:
            st.info("No results found yet. Open the **Run pipeline** tab, or run "
                    "`python run_pipeline.py --seq-root <folder> --name <sequence>` in a terminal.")
else:
    summ = pd.read_csv(p("results", "player_summary.csv"))

    # ------------------------------------------------------------ overview
    with t_over:
        c = st.columns(4)
        kpi(c[0], len(summ), "Tracked players")
        kpi(c[1], f"{summ.distance_m.mean():.0f} m", "Mean distance")
        kpi(c[2], f"{summ.top_speed_kmh.max():.1f} km/h", "Fastest top speed")
        kpi(c[3], int(summ.sprints.sum()), "Sprints (total)")
        st.write("")
        a, b = st.columns([3, 2])
        with a:
            st.markdown("#### Accuracy against ground truth")
            ev = read_text(p("evaluation.txt"))
            if ev:
                st.code(ev, language=None)
            else:
                st.caption("No evaluation file (the pipeline was run with --skip-eval).")
        with b:
            st.markdown("#### Camera (homography) quality")
            shown = False
            for name in ("homography_clean_report.txt", "speed_validation.txt", "homography_report.txt"):
                txt = read_text(p(name))
                if txt:
                    with st.expander(name):
                        st.code(txt, language=None)
                    shown = True
            if not shown:
                st.caption("No camera reports found.")

    # ----------------------------------------------------------- game plan
    with t_plan:
        rep_path = p("results", "strategy_report.json")
        if not os.path.exists(rep_path):
            st.info("No game plan yet for this sequence.")
            if st.button("Generate game plan"):
                box = st.empty()
                rc = run_live([sys.executable, os.path.join(HERE, "strategy.py"), "--out-dir", p()], box)
                st.success("Done. Reload the page.") if rc == 0 else st.error(f"Failed (exit code {rc}). See the log above.")
        else:
            report = json.load(open(rep_path, encoding="utf-8"))
            tr = report["teams"].get(str(my_team), {})
            if "error" in tr:
                st.warning(tr["error"])
            else:
                conf = tr["confidence"]
                wp = tr["win_probability"]
                st.markdown(f"### Game plan for Team {my_team}")
                st.markdown(f'<span class="pill amber">Confidence: {esc(conf["level"])}</span>'
                            f'<span class="pill">{conf["seconds_used"]:.0f} s of data used</span>'
                            f'<span class="pill">Attacking towards {"right" if tr["attack_direction"] == "+x" else "left"}</span>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="note">{esc(report["disclaimer"])} {esc(conf["note"])}</div>', unsafe_allow_html=True)

                left, right = st.columns([2, 3])
                with left:
                    up = wp["uplift"] * 100
                    lo, hi = (v * 100 for v in wp["uplift_range"])
                    sign = "+" if up >= 0 else ""
                    st.markdown(f"""
<div class="card wp">
  <div class="row"><div><div class="n before">{wp['before'] * 100:.0f}%</div><div class="cap">Now</div></div>
  <div class="arrow">→</div>
  <div><div class="n after">{wp['after'] * 100:.0f}%</div><div class="cap">With the plan</div></div></div>
  <div class="up">{sign}{up:.1f} percentage points</div>
  <div class="rng">Likely range {lo:+.0f} to {hi:+.0f} pts (model sensitivity)</div>
</div>""", unsafe_allow_html=True)
                    st.markdown("##### Shape scores")
                    st.caption("Solid bar = now; faded bar = after the plan. Green is inside the reference range.")
                    before, after = tr["scores_before"], tr["scores_after"]
                    mb, ma = tr["metrics"], tr["metrics_after"]
                    bars = ""
                    for k in ("control", "pressure", "length", "line_gap", "width", "line_height"):
                        if k not in mb:
                            continue
                        det = FMT[k](mb[k]) + (f" → {FMT[k](ma[k])}" if abs(ma[k] - mb[k]) > 0.4 else "")
                        bars += score_bar(LABEL[k], before[k], after[k], det)
                    st.markdown(f'<div class="card">{bars}</div>', unsafe_allow_html=True)
                with right:
                    img = p("results", tr.get("image", ""))
                    if tr.get("image") and os.path.exists(img):
                        st.image(img)
                    else:
                        st.caption("No before/after picture available.")

                st.markdown("#### What to change")
                recs = tr.get("recommendations", [])
                if not recs:
                    st.success(report["teams"][str(my_team)].get("summary", "No change recommended from this clip."))
                for r in recs:
                    eff = (f'<span class="effect">Estimated effect: {r["effect_pts"]:+.1f} pts win probability</span>'
                           if r.get("effect_pts") is not None else
                           '<span class="effect" style="color:#93A4BF">Supports the changes above (not scored separately)</span>')
                    st.markdown(f"""
<div class="card">
  <span class="badge b-{esc(r['priority'])}">{esc(r['priority'])} priority</span>
  <h4>{esc(r['title'])}</h4>
  <div class="lab">What we measured</div><p>{esc(r['observation'])}</p>
  <div class="lab">What to do</div><p>{esc(r['action'])}</p>
  {eff}
</div>""", unsafe_allow_html=True)

                notes = tr.get("player_notes", [])
                if notes:
                    st.markdown("#### Individual players")
                    for n in notes:
                        st.markdown(f'<div class="card"><h4>{esc(n["title"])}</h4><p>{esc(n["detail"])}</p></div>',
                                    unsafe_allow_html=True)

                with st.expander("How is the win probability calculated?"):
                    st.markdown(
                        "Each tactical measure is scored from 0 to 1 against a reference range, then the scores are combined "
                        "with fixed weights into one *shape index* per team. The win probability is a logistic curve of the "
                        "difference between the two teams' indexes. For the 'with the plan' number, the recommended changes "
                        "are applied to the **real tracked positions** and everything is measured again.")
                    w = report.get("weights", {})
                    st.table(pd.DataFrame({"Measure": [LABEL[k] for k in w], "Weight": [f"{v * 100:.0f}%" for v in w.values()]}))
                    st.markdown(
                        "The reference ranges and weights are **assumptions** (common coaching rules of thumb), not values "
                        "learned from match results, and a single short clip cannot show how a team performs over a match. "
                        "Use the number to compare *now* with *after the plan*. To turn it into a real forecast, fit the "
                        "weights on historical match data.")
                if st.button("Re-generate game plan"):
                    box = st.empty()
                    rc = run_live([sys.executable, os.path.join(HERE, "strategy.py"), "--out-dir", p()], box)
                    st.success("Done. Reload the page.") if rc == 0 else st.error(f"Failed (exit code {rc}).")

    # ------------------------------------------------------- video & radar
    with t_vid:
        a, b = st.columns(2)
        for col, title, base in ((a, "Annotated detections", "annotated"), (b, "Top-down radar", "radar")):
            with col:
                st.markdown(f"#### {title}")
                h264, raw = p(base + "_h264.mp4"), p(base + ".mp4")
                if os.path.exists(h264):
                    st.video(h264)
                elif os.path.exists(raw):
                    st.warning("Browser-playable version missing (`pip install imageio-ffmpeg`, then re-run "
                               "the pipeline). The raw file is in the outputs folder.")
                else:
                    st.caption("Not available.")

    # ------------------------------------------------------------ heatmaps
    with t_team:
        st.markdown("#### Team heatmaps")
        st.caption("Where each team spent its time (blurred 2-D occupancy, normalised per team).")
        imgs = sorted(f for f in os.listdir(p("results")) if f.startswith("heatmap_team_"))
        cols = st.columns(max(len(imgs), 1))
        for col, f in zip(cols, imgs):
            col.image(p("results", f), caption=f.replace("heatmap_", "").replace(".png", "").replace("_", " ").title())

    # ------------------------------------------------------------- players
    with t_play:
        label = lambda r: f"#{r.id}  (team {r.team}, {r.distance_m:.0f} m)"
        rows = list(summ.sort_values("distance_m", ascending=False).itertuples())
        pick = st.selectbox("Player track", rows, format_func=label)
        c = st.columns(5)
        kpi(c[0], f"{pick.seconds:.1f} s", "Tracked")
        kpi(c[1], f"{pick.distance_m:.0f} m", "Distance")
        kpi(c[2], f"{pick.top_speed_kmh:.1f} km/h", "Top speed")
        kpi(c[3], f"{pick.avg_speed_kmh:.1f} km/h", "Average speed")
        kpi(c[4], int(pick.sprints), "Sprints")
        st.write("")
        a, b = st.columns(2)
        hm, sp = p("results", f"heatmap_player_{pick.id}.png"), p("results", f"speed_player_{pick.id}.png")
        if os.path.exists(hm):
            a.image(hm, caption="Heatmap")
        if os.path.exists(sp):
            b.image(sp, caption="Speed profile")
        st.caption("Track IDs can split when the tracker loses a player, so one real player may appear "
                   "under several IDs.")

    # ---------------------------------------------------------------- data
    with t_data:
        st.dataframe(summ)
        st.download_button("Download player_summary.csv", summ.to_csv(index=False), "player_summary.csv")

# -------------------------------------------------------------- run pipeline
with t_run:
    st.markdown("#### Run the pipeline on a SoccerNet-GSR sequence")
    st.caption("This can take 15-30 minutes on a CPU.")
    c = st.columns(3)
    seq_root = c[0].text_input("Sequence root folder", r"SoccerNet\SN-GSR-2025\valid")
    name = c[1].text_input("Sequence name", "SNGS-021")
    model = c[2].selectbox("YOLO model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt"], index=2)
    if st.button("Run pipeline"):
        cmd = [sys.executable, os.path.join(HERE, "run_pipeline.py"), "--seq-root", seq_root,
               "--name", name, "--model", model, "--out-root", root_abs]
        st.code(" ".join(cmd), language=None)
        rc = run_live(cmd, st.empty())
        if rc == 0:
            st.success("Finished. Reload the page and pick the sequence in the sidebar.")
        else:
            st.error(f"Pipeline failed (exit code {rc}). See the log above.")
