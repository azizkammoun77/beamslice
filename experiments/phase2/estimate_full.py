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
  python experiments/phase2/estimate_full.py --pos opp_x50 --detect-ms 0 10 20 50 100 200 --json F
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


CASES = [("single", "-"), ("static", "-"), ("ho", "reactive"), ("ho", "oracle"), ("ho", "predictor"),
         ("dcswitch", "reactive"), ("dcswitch", "oracle"), ("dcswitch", "predictor"),
         ("dupsel", "reactive"), ("dupsel", "oracle"), ("dupsel", "predictor"), ("dupall", "-")]


def load(pos):
    """Everything that does not depend on the delays: per UE of runs 0 and 1."""
    sp = D.load_split("test_cars")
    zp = np.load(os.path.join(G.OUT, "pred_test_cars_frozen.npz"))
    thr = json.load(open(os.path.join(HERE, "traces", f"test_cars_2gnb_{pos}_predictor.json")))
    ues = []
    for run in (0, 1):
        d = sp.runs[run]
        z = np.load(os.path.join(G.OUT, f"test_cars_run{run}_every10.npz"))
        s2s = z["snr"][list(z["names"]).index(pos)]          # [600, U]
        T, U = d["best_snr"].shape
        s1 = d["best_snr"].astype(float)
        s2 = np.repeat(s2s, 10, axis=0)[:T]
        g2 = np.median(s2s, 0) > np.median(s1[z["steps"]], 0)
        m = sp.index[:, 0] == run
        for u in range(U):
            mu = m & (sp.index[:, 1] == u)
            warnp = {}
            for seed in (0, 1, 2):
                warnp[seed] = np.zeros(T, int)
                p = zp[f"seed{seed}"][mu, H_IDX]
                warnp[seed][sp.index[mu, 2]] = (p >= thr[str(seed)]["threshold"]).astype(int)
            ues.append(dict(s1=s1[:, u], s2=s2[:, u], g2=bool(g2[u]), drop=d["drop"][:, u],
                            obs=d["obs_drop"][:, u], warnp=warnp))
    return ues


def estimate(ues, thr=-5.0, detect_ms=10, ho_ms=50, cases=CASES):
    """{case: array [seed, (violated UE-window %, duplicating %, switches/UE-min, lost-step %)]}"""
    det, ho = detect_ms // 10, ho_ms // 10
    res = {c: [] for c in cases}
    for c in cases:
        st, kind = c
        for seed in ((0, 1, 2) if kind == "predictor" else (0,)):      # only the predictor has seeds
            viol = nwin = sw_n = lost = steps = 0
            dup = 0.0
            for x in ues:
                ok1, ok2, T = x["s1"] >= thr, x["s2"] >= thr, len(x["s1"])
                if st == "static":
                    dl, du, sw = (ok2 if x["g2"] else ok1), np.zeros(T, bool), 0
                else:
                    w = E.warnings(x["drop"], x["obs"], x["warnp"][seed], kind, det) if kind != "-" else np.zeros(T, bool)
                    dl, du, sw = E.simulate(ok1, ok2, w, st, ho)
                dl, du = dl[100:], du[100:]                     # t >= 1 s (label warm-up)
                nw = len(dl) // 10
                viol += int((~dl[: nw * 10].reshape(nw, 10)).any(1).sum())
                nwin += nw
                lost += int((~dl).sum())
                steps += len(dl)
                dup += du.sum() / len(du)
                sw_n += sw
            res[c].append((100 * viol / nwin, 100 * dup / len(ues), sw_n / (len(ues) * 59 / 60),
                           100 * lost / steps))
    return {c: np.array(v) for c, v in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="opp_x50")
    ap.add_argument("--thr", type=float, default=-5.0)
    ap.add_argument("--detect-ms", type=int, nargs="+", default=[10])
    ap.add_argument("--ho-ms", type=int, default=50)
    ap.add_argument("--json", default=None, help="also write {detect_ms: {case: rows}}")
    a = ap.parse_args()
    ues = load(a.pos)
    events = sum(int(np.sum((np.diff((x["s1"] < a.thr).astype(int)) == 1)[100:])) for x in ues)
    out = {}
    for det in a.detect_ms:
        res = estimate(ues, a.thr, det, a.ho_ms)
        out[det] = {"/".join(c): v.tolist() for c, v in res.items()}
        print(f"\n{a.pos}, thr {a.thr:+.0f} dB, detection {det} ms, handover {a.ho_ms} ms; test_cars runs 0+1, "
              f"{len(ues)} UEs x 59 s; gNB-1 deep-fade onsets: {events}; mean ± std over predictor seeds 0-2\n")
        print("| strategy | trigger | violated UE-windows % | lost UE-time % | duplicating % of UE-time | switches /UE-min |")
        print("|---|---|---|---|---|---|")
        for c, v in res.items():
            print(f"| {c[0]} | {c[1]} | {v[:, 0].mean():.2f}" + (f" ± {v[:, 0].std():.2f}" if len(v) > 1 else "")
                  + f" | {v[:, 3].mean():.3f} | {v[:, 1].mean():.1f} | {v[:, 2].mean():.2f} |")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
