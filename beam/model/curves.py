#!/usr/bin/env python3
"""Event recall vs false alarms per UE-minute for the stage-1 LightGBM blockage models.

Retrains the seed-0 model per horizon with the hyperparameters stage1.py chose on val
(read from stage1.json), sweeps the alarm threshold on every evaluation split and marks
the operating point fixed on val (max onset F1). The curves are descriptive: no choice
is made from them.

  ~/venvs/ns3ml/bin/python beam/model/curves.py
"""
import json
import os
import sys

THREADS = 6
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
import stage1 as S1  # noqa: E402

FIG = os.path.join(os.path.dirname(__file__), "..", "figures", "phase1_4_recall_vs_false_alarms.png")
N_THR = 60


def main():
    res = json.load(open(os.path.join(S1.OUT, "stage1.json")))
    S = S1.prepare(D.SPLITS)
    curves = {}
    for h in D.HORIZONS_MS:
        params = res["meta"]["choices"][f"drop_params_{h}"]
        ytr, yva = S["train"]["tg"][h]["drop"], S["val"]["tg"][h]["drop"]
        b = S1.lgb_fit(params, S["train"]["X"], ytr, S["val"]["X"], yva, S1.SEEDS[0], "binary")
        pv = b.predict(S["val"]["X"], num_iteration=b.best_iteration)
        thr_val = M.fit_thresholds(yva, pv, S["val"]["drop_now"])["onset"]["f1"]
        # one threshold grid for all splits: val-score quantiles, log-spaced towards the
        # top (the strict, low-false-alarm end), plus the val operating point
        grid = np.unique(np.r_[np.quantile(pv, 1 - np.logspace(-4.5, np.log10(0.5), N_THR)),
                               thr_val])
        k = D.h_steps(h)
        for n in D.EVAL_SPLITS:
            p = pv if n == "val" else b.predict(S[n]["X"], num_iteration=b.best_iteration)
            pts = []
            for thr in grid:
                e = M.event_metrics(S[n]["split"], k, p >= thr)
                pts.append((float(thr), e["event_recall"], e["false_alarms_per_min"]))
            curves.setdefault(n, {})[h] = dict(points=pts, val_threshold=float(thr_val))
            S1.log(f"h={h} {n}: {len(pts)} thresholds")
    out = os.path.join(S1.OUT, "stage1_recall_vs_fa.json")
    json.dump(curves, open(out, "w"), indent=1)
    plot(curves, FIG)
    S1.log(f"wrote {out} and {FIG}")


def plot(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    splits = list(curves)
    fig, axs = plt.subplots(1, len(splits), figsize=(4.2 * len(splits), 3.8), sharey=True)
    colors = {100: "#1f77b4", 200: "#ff7f0e", 300: "#2ca02c"}
    for ax, n in zip(axs, splits):
        for h, c in curves[n].items():
            pts = np.array(c["points"])            # in threshold order (parametric curve)
            ax.plot(pts[:, 2], 100 * pts[:, 1], color=colors[int(h)], lw=1.5, marker=".",
                    ms=3, label=f"h = {h} ms")
            v = pts[np.argmin(np.abs(pts[:, 0] - c["val_threshold"]))]
            ax.plot(v[2], 100 * v[1], "o", color=colors[int(h)], ms=6, mec="k")
        ax.set_xscale("log")
        ax.set_xlim(0.03, 100)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3, which="both")
        ax.set_title(n + (" (seen in development)" if n == "test_etoile" else ""), fontsize=10)
        ax.set_xlabel("false alarms per UE-minute")
    axs[0].set_ylabel("drop events warned ≥ h ahead (%)")
    axs[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Stage-1 LightGBM (seed 0): event recall vs false alarms; "
                 "dot = threshold fixed on val (max onset F1)", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
