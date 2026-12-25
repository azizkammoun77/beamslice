#!/usr/bin/env python3
"""Trace-level estimate of the two-gNB strategies, before ns-3 (docs/phase2-design.md §8).

On the ns-3 trace window (sim 0.3-10 s = trace 2.3-12 s, 97 URLLC windows of 100 ms, URLLC
slots = test_cars run 0 UEs 0-5): a robot-step is delivered if one of the active paths has
absolute SNR (ref - att, ref = gNB 1's unblocked Sionna level) >= --thr dB (default -5 dB:
below it every phase-2 window was violated, §7.4); a handover blanks --ho-ms after each
switch. A window is violated if any robot-step in it is not delivered (the URLLC SLA allows
0.1 % loss of ~300 packets, i.e. none). Warnings exactly as in ns-3: reactive = observed drop
acted on --detect-ms later, held 200 ms; oracle = in a drop or an onset within 200 ms;
predictor = the frozen model's alarm (warn column) held 200 ms OR the reactive rule.

  python experiments/phase2/estimate_2gnb.py --pos opp_x50
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calib_offsets import trace_levels  # noqa: E402

N_U = 6
WARN, HOLD = 20, 20      # steps (200 ms)


def warnings(drop, obs, warnp, kind, detect):
    T = len(drop)
    w = np.zeros(T, bool)
    obs_l = np.concatenate([np.zeros(detect, bool), obs[:T - detect].astype(bool)]) if detect else obs.astype(bool)
    if kind == "oracle":
        on = np.flatnonzero(np.diff(drop.astype(int)) == 1) + 1          # onset steps
        w |= drop.astype(bool)
        for o in on:
            w[max(0, o - WARN):o] = True
        return w
    last = -10**9
    lasta = -10**9
    for t in range(T):
        if obs_l[t]:
            last = t
        if kind == "predictor" and warnp[t]:
            lasta = t
        w[t] = (t - last <= HOLD) or (kind == "predictor" and (t - lasta <= HOLD or obs_l[t]))
    return w


def simulate(ok1, ok2, w, strategy, ho):
    """delivered[T], duplicating[T], switches for one robot."""
    T = len(ok1)
    if strategy == "single":
        return ok1.copy(), np.zeros(T, bool), 0
    if strategy == "dupall":
        return ok1 | ok2, np.ones(T, bool), 0
    if strategy == "dcswitch":
        return np.where(w, ok2, ok1), np.zeros(T, bool), int(np.sum(np.diff(w.astype(int)) != 0))
    if strategy == "dupsel":
        return np.where(w, ok1 | ok2, ok1), w.copy(), 0
    if strategy == "ho":
        d = np.where(w, ok2, ok1).copy()
        sw = np.flatnonzero(np.diff(w.astype(int)) != 0) + 1
        for s in sw:
            d[s:s + ho] = False
        return d, np.zeros(T, bool), len(sw)
    raise ValueError(strategy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pos", default="opp_x50")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--thr", type=float, nargs="+", default=[-5.0, 5.0])
    ap.add_argument("--detect-ms", type=int, default=10)
    ap.add_argument("--ho-ms", type=int, default=50)
    a = ap.parse_args()
    ref, _, _ = trace_levels("test_cars", [0, 1])
    t0, t1 = (300 + 2000) // 10, (10000 + 2000) // 10              # trace steps of the window
    nwin = (t1 - t0) // 10
    det, ho = a.detect_ms // 10, a.ho_ms // 10
    cases = [("single", "-"), ("static", "-"), ("ho", "reactive"), ("ho", "oracle"),
             ("ho", "predictor"), ("dcswitch", "reactive"), ("dcswitch", "oracle"),
             ("dcswitch", "predictor"), ("dupsel", "reactive"), ("dupsel", "oracle"),
             ("dupsel", "predictor"), ("dupall", "-")]
    for thr in a.thr:
        res = {c: [] for c in cases}
        for s in a.seeds:
            tr = pd.read_csv(os.path.join(HERE, "traces", f"test_cars_2gnb_{a.pos}_seed{s}.csv"))
            snr1 = np.stack([ref[u] - tr[f"att{u}"].values for u in range(N_U)], 1)
            snr2 = np.stack([ref[u] - tr[f"g2att{u}"].values for u in range(N_U)], 1)
            ok1, ok2 = snr1 >= thr, snr2 >= thr
            # static: per robot the gNB with the better median SNR over the traced part (0-14 s)
            g2 = np.median(snr2[:1400], 0) > np.median(snr1[:1400], 0)
            for c in cases:
                st, kind = c
                deliv, dup, nsw = [], [], 0
                for u in range(N_U):
                    if st == "static":
                        d, du, sw = (ok2 if g2[u] else ok1)[:, u], np.zeros(len(ok1), bool), 0
                    else:
                        w = warnings(tr[f"drop{u}"].values, tr[f"obs{u}"].values,
                                     tr[f"warn{u}"].values, kind, det) if kind != "-" else np.zeros(len(ok1), bool)
                        d, du, sw = simulate(ok1[:, u], ok2[:, u], w, st, ho)
                    deliv.append(d[t0:t1])
                    dup.append(du[t0:t1])
                    nsw += sw if st != "static" else 0
                D = np.stack(deliv, 1)[: nwin * 10].reshape(nwin, 10, N_U)
                viol = (~D).any(axis=(1, 2)).sum()
                res[c].append((viol, 100 * np.mean(dup), nsw))
            if thr == a.thr[0] and s == a.seeds[0]:
                print("static association (better median SNR -> gNB 2): STATIC_G2=" + ",".join(map(str, g2.astype(int))))
        print(f"\n{a.pos}, thr {thr:+.0f} dB, detection {a.detect_ms} ms, handover {a.ho_ms} ms; "
              f"violated URLLC windows of {nwin} (mean over predictor seeds {a.seeds}):")
        print("| strategy | trigger | violated windows | % | duplicating % of robot-time | switches |")
        print("|---|---|---|---|---|---|")
        for c in cases:
            v = np.array(res[c], float)
            print(f"| {c[0]} | {c[1]} | {v[:, 0].mean():.1f} | {100 * v[:, 0].mean() / nwin:.1f} | "
                  f"{v[:, 1].mean():.1f} | {v[:, 2].mean():.0f} |")


if __name__ == "__main__":
    main()
