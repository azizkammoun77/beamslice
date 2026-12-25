#!/usr/bin/env python3
"""Trace-level estimate of the two-gNB strategies on the FULL held-out runs (docs/phase2 §8.3).

The ns-3 window (10 s of run 0, 6 robots) holds a single gNB-1 deep blockage; this extends
the estimate of estimate_2gnb.py to test_cars runs 0 and 1, all 8 UEs, t = 1-60 s (run 2 is
the predictor's calibration run and is left out). gNB 1 at 10 ms (the stored Sionna run),
gNB 2 from the 100 ms re-trace (second_gnb.py --every 10, each sample held for its 100 ms),
the observed drop and the true label from the dataset, the frozen model's alarms from the
cached predictions with the per-site thresholds of export_trace2.py. A UE-window (100 ms)
is violated if any of its 10 ms steps is not delivered (active-path SNR < --thr) or falls in a
handover gap. Rules as in ns-3 / estimate_2gnb.py.

  python experiments/phase2/estimate_full.py --pos opp_x50
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "beam", "model"))
import estimate_2gnb as E  # noqa: E402
import second_gnb as G  # noqa: E402
import data as D  # noqa: E402

H_IDX = 1   # horizon 200 ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="opp_x50")
    ap.add_argument("--thr", type=float, default=-5.0)
    ap.add_argument("--detect-ms", type=int, default=10)
    ap.add_argument("--ho-ms", type=int, default=50)
    a = ap.parse_args()
    sp = D.load_split("test_cars")
    zp = np.load(os.path.join(G.OUT, "pred_test_cars_frozen.npz"))
    thr_pred = json.load(open(os.path.join(HERE, "traces", f"test_cars_2gnb_{a.pos}_predictor.json")))
    det, ho = a.detect_ms // 10, a.ho_ms // 10
    cases = [("single", "-"), ("static", "-"), ("ho", "reactive"), ("ho", "oracle"), ("ho", "predictor"),
             ("dcswitch", "reactive"), ("dcswitch", "oracle"), ("dcswitch", "predictor"),
             ("dupsel", "reactive"), ("dupsel", "oracle"), ("dupsel", "predictor"), ("dupall", "-")]
    res = {c: [] for c in cases}
    events = 0
    for seed in (0, 1, 2):
        p = zp[f"seed{seed}"][:, H_IDX]
        thr_p = thr_pred[str(seed)]["threshold"]
        V = {c: [0, 0, 0.0, 0] for c in cases}      # violated windows, windows, dup steps, switches
        for run in (0, 1):
            d = sp.runs[run]
            z = np.load(os.path.join(G.OUT, f"test_cars_run{run}_every10.npz"))
            s2s = z["snr"][list(z["names"]).index(a.pos)]          # [600, U]
            T, U = d["best_snr"].shape
            s1 = d["best_snr"].astype(float)
            s2 = np.repeat(s2s, 10, axis=0)[:T]
            ok1, ok2 = s1 >= a.thr, s2 >= a.thr
            g2 = np.median(s2s, 0) > np.median(s1[z["steps"]], 0)
            m = sp.index[:, 0] == run
            for u in range(U):
                warnp = np.zeros(T, int)
                mu = m & (sp.index[:, 1] == u)
                warnp[sp.index[mu, 2]] = (p[mu] >= thr_p).astype(int)
                drop, obs = d["drop"][:, u], d["obs_drop"][:, u]
                if seed == 0:
                    events += int(np.sum((np.diff((~ok1[:, u]).astype(int)) == 1)[100:]))
                for c in cases:
                    st, kind = c
                    if st == "static":
                        dl, du, sw = (ok2 if g2[u] else ok1)[:, u], np.zeros(T, bool), 0
                    else:
                        w = E.warnings(drop, obs, warnp, kind, det) if kind != "-" else np.zeros(T, bool)
                        dl, du, sw = E.simulate(ok1[:, u], ok2[:, u], w, st, ho)
                    dl, du = dl[100:], du[100:]                     # t >= 1 s (label warm-up)
                    nw = len(dl) // 10
                    V[c][0] += int((~dl[: nw * 10].reshape(nw, 10)).any(1).sum())
                    V[c][1] += nw
                    V[c][2] += du.sum() / len(du)
                    V[c][3] += sw
        for c in cases:
            res[c].append((100 * V[c][0] / V[c][1], 100 * V[c][2] / 16, V[c][3] / (16 * 59 / 60)))
    print(f"{a.pos}, thr {a.thr:+.0f} dB, detection {a.detect_ms} ms, handover {a.ho_ms} ms; test_cars runs 0+1, "
          f"16 UEs x 59 s; gNB-1 deep-fade onsets: {events}; mean over predictor seeds 0-2")
    print("| strategy | trigger | violated UE-windows % | duplicating % of UE-time | switches /UE-min |")
    print("|---|---|---|---|---|")
    for c in cases:
        v = np.array(res[c])
        print(f"| {c[0]} | {c[1]} | {v[:, 0].mean():.2f} ± {v[:, 0].std():.2f} | {v[:, 1].mean():.1f} | {v[:, 2].mean():.2f} |")


if __name__ == "__main__":
    main()
