#!/usr/bin/env python3
"""Figures of the two-gNB go/no-go (docs/phase2-design.md §8) -> docs/figures/.

  phase2_2gnb_stage1.png  ns-3 URLLC violations per strategy (seeds as dots), 50 m along,
                          default beam allocation vs round robin
  phase2_2gnb_fade.png    one gNB-1 blockage: both links' SNR, when each trigger fires
  phase2_2gnb_delay.png   trace-level estimate: violations vs reaction delay

  python experiments/phase2/figures_2gnb.py [stage1 fade delay]
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "beam", "model"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = os.path.join(HERE, "..", "results", "phase2", "2gnb")
OUT = os.path.join(HERE, "..", "..", "docs", "figures")
INK, INK2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
COL = {"reactive": "#257de0", "oracle": "#f47230", "predictor": "#00b894", "-": NEUTRAL}
NAME = {"reactive": "reactive", "oracle": "perfect warnings (oracle)", "predictor": "real predictor"}
plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": GRID,
                     "xtick.color": INK2, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 10.5,
                     "figure.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white"})

ROWS = [("single", "oracle", "gNB 1 only"), ("static", "oracle", "Static, better median SNR"),
        ("nearside", "oracle", "Static, near-side gNB"), None,
        ("ho", "reactive", "Handover, reactive"), ("ho", "oracle", "Handover, oracle"),
        ("ho", "predictor", "Handover, predictor"), None,
        ("dcswitch", "reactive", "DC switching, reactive"), ("dcswitch", "oracle", "DC switching, oracle"),
        ("dcswitch", "predictor", "DC switching, predictor"), None,
        ("dupsel", "reactive", "Selective duplication, reactive"),
        ("dupsel", "oracle", "Selective duplication, oracle"),
        ("dupsel", "predictor", "Selective duplication, predictor"), None,
        ("dupall", "oracle", "Always-on duplication")]


def stage1():
    panels = [("opp_x50", "Default beam allocation (by queue size)"),
              ("opp_x50_ROUND_ROBIN", "Round-robin beam allocation")]
    panels = [p for p in panels if os.path.exists(os.path.join(RES, "stage1", p[0], "summary.json"))]
    fig, axs = plt.subplots(1, len(panels), figsize=(4.4 * len(panels) + 1.4, 4.8), sharey=True, sharex=True, squeeze=False)
    for ax, (d, title) in zip(axs[0], panels):
        S = json.load(open(os.path.join(RES, "stage1", d, "summary.json")))
        near = os.path.join(RES, "stage1", d + "_nearside", "summary.json")
        if os.path.exists(near):
            S["nearside_oracle_ho50_xn1"] = json.load(open(near))["static_oracle_ho50_xn1"]
        y, ticks = 0.0, []
        for r in ROWS:
            if r is None:
                y += 0.55
                continue
            st, tr, lab = r
            key = f"{st}_{tr}_ho50_xn1"
            ticks.append((y, lab))
            if key in S:
                v = [x["URLLC_viol"] for x in S[key].values()]
                c = COL["-"] if st in ("single", "static", "nearside", "dupall") else COL[tr]
                ax.barh(y, np.mean(v), height=0.62, color=c, alpha=0.92, zorder=2)
                ax.scatter(v, [y] * len(v), s=22, color="white", edgecolor=INK, linewidth=0.9, zorder=3, clip_on=False)
                ax.text(40, y, f"{np.mean(v):.1f}", va="center", ha="right", fontsize=9, color=INK)
            else:
                ax.text(40, y, "not run", va="center", ha="right", fontsize=8.5, color=INK2)
            y += 1
        ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color=GRID, zorder=0)
        ax.set_axisbelow(True)
        ax.set_title(title)
        ax.set_xlabel("URLLC windows violating the SLA (%)")
        ax.set_xlim(0, 36)
        ax.set_xticks(range(0, 36, 5))
        ax.text(40, -0.85, "mean", ha="right", va="center", fontsize=8.5, color=INK2)
    axs[0][0].invert_yaxis()
    fig.text(0.01, -0.03, "ns-3, bars: mean of 3 seeds, dots: each seed. gNB 2 on the opposite facade, 50 m along the street; 10 s window; planned SLA metric (not edge-corrected).",
             fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "phase2_2gnb_stage1.png"))


def fade(run=0, ue=2, onset_ms=2370, before=450, after=650):
    import estimate_full as EF
    x = EF.load("opp_x50")[run * 8 + ue]
    t = np.arange(len(x["s1"])) * 10
    m = (t >= onset_ms - before) & (t <= onset_ms + after)
    tr = t[m] - onset_ms
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    lo = -30
    ax.axhspan(lo, -5, color="#f4f4f4", zorder=0)
    ax.text(40, -12.5, "link lost (below −5 dB)", fontsize=8.5, color=INK2)
    ax.plot(tr, np.clip(x["s1"][m], lo, None), color=INK, lw=2, zorder=3)
    ax.plot(tr, np.clip(x["s2"][m], lo, None), color=NEUTRAL, lw=2, zorder=2)
    ax.text(-before + 8, x["s1"][m][0] + 3, "gNB 1 (serving)", fontsize=9, color=INK)
    ax.text(after - 8, x["s2"][m][-1] + 3, "gNB 2 (backup)", fontsize=9, color=INK2, ha="right")
    first = {}
    near = (t >= onset_ms - before) & (t <= onset_ms + 200)
    al = [t[near & (x["warnp"][s] == 1)] for s in (0, 1, 2)]
    al = [a[0] for a in al if len(a)]
    if al:
        first["predictor"] = float(np.median(al))
    first["oracle"] = float(onset_ms - 200)
    ob = t[near & (x["obs"] == 1)]
    first["reactive"] = float(ob[0] + 10)
    top = 96
    for i, (k, v) in enumerate(sorted(first.items(), key=lambda kv: kv[1])):
        ax.axvline(v - onset_ms, color=COL[k], lw=2, ls="-", ymax=(top - 8.6 * i - lo) / (102 - lo), zorder=1)
        ax.text(v - onset_ms + 7, top - 8.6 * i, f"{NAME[k]}: {v - onset_ms:+.0f} ms", fontsize=8.8, va="center")
    ax.set_ylim(lo, 102)
    ax.set_yticks([-20, 0, 20, 40, 60])
    ax.set_xlim(-before, after)
    ax.set_xlabel("Time from the loss of the gNB-1 link (ms)")
    ax.set_ylabel("Best-beam SNR (dB)")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_title("One bus blockage: the link falls in a single 10 ms step")
    fig.savefig(os.path.join(OUT, "phase2_2gnb_fade.png"))
    print("fade", first, "alarms per seed", al)


def delay():
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    J = json.load(open(os.path.join(RES, "estimates", "detect_opp_x50.json")))
    ds = sorted(int(k) for k in J if int(k) > 0)
    for tr in ("reactive", "predictor", "oracle"):
        v = [np.array(J[str(d)][f"dcswitch/{tr}"])[:, 0] for d in ds]
        mu = np.array([x.mean() for x in v])
        ax.plot(ds, mu, color=COL[tr], lw=2, marker="o", ms=6, mec="white", mew=1.2, zorder=3)
        dy = {"reactive": 0.0, "predictor": 0.012, "oracle": -0.012}[tr]
        ax.text(ds[-1] + 5, mu[-1] + dy, NAME[tr], va="center", fontsize=9)
    ax.set_xlim(0, 300)
    ax.set_ylim(0, None)
    ax.set_xticks([10, 50, 100, 150, 200])
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Delay from the measured drop to the path switch (ms)")
    ax.set_ylabel("Violated UE-windows (%)")
    ax.set_title("DC switching: the value of prediction grows with the reaction delay")
    s = np.array(J["10"]["single/-"])[0, 0]
    ax.text(0.0, -0.27, f"Trace-level estimate, 16 UEs × 59 s, 26 deep fades. One gNB: {s:.2f} %.", fontsize=8.5,
            color=INK2, transform=ax.transAxes)
    fig.savefig(os.path.join(OUT, "phase2_2gnb_delay.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (sys.argv[1:] or ["stage1", "fade", "delay"]):
        globals()[f]()
