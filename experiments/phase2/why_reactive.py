#!/usr/bin/env python3
"""Why is reactive DC switching nearly as good as perfect warnings? (docs/phase2-design.md §8.4)

For every gNB-1 deep fade (SNR falls below --thr = -5 dB, the level where URLLC is lost) in
test_cars runs 0 and 1 (16 UEs, t >= 1 s): the time from the observed drop flag (obs_drop,
10 dB under the reference, what the gNB measures) to the loss of the link. A reactive rule
that acts --detect-ms after the flag loses nothing if that time is longer. Also counts the
drops that never reach the deep-fade level (no action needed at all).

  python experiments/phase2/why_reactive.py
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "beam", "model"))
import data as D  # noqa: E402

OUT = os.path.join(HERE, "..", "results", "phase2", "2gnb", "estimates")


def predictor_leads(thr, pos="opp_x50", quiet_ms=1000):
    """Warning time before each separate outage (the first deep fade after >= quiet_ms with the
    link up), when the warning must come BEFORE the loss (e.g. the application has to be told):
    lead = how long the warning (alarm held 200 ms, no reactive fallback) has been on at the loss."""
    import estimate_full as EF
    ues = EF.load(pos)
    q, H = quiet_ms // 10, 20
    ev = []
    for i, x in enumerate(ues):
        low = x["s1"] < thr
        ev += [(i, f) for f in np.flatnonzero(np.diff(low.astype(int)) == 1) + 1
               if f >= 100 and not low[max(0, f - q):f].any()]
    print(f"separate outages (>= {quiet_ms} ms after the previous one): {len(ev)}")

    def lead(on, f):
        n = 0
        while f - 1 - n >= 0 and on[f - 1 - n]:
            n += 1
        return 10 * n
    held = lambda a: np.convolve(a, np.ones(H + 1), "full")[:len(a)] > 0  # noqa: E731
    out = {"reactive": [[lead(held(ues[i]["obs"]), f) for i, f in ev]]}
    out["predictor"] = [[lead(held(ues[i]["warnp"][s]), f) for i, f in ev] for s in (0, 1, 2)]
    out["predictor or observed drop (deployed rule)"] = [
        [lead(held(np.maximum(ues[i]["warnp"][s], ues[i]["obs"])), f) for i, f in ev] for s in (0, 1, 2)]
    abrupt = np.array(out["reactive"][0]) == 0
    v = np.array(out["predictor"])[:, abrupt]
    print(f"  abrupt outages (no observed drop before): {abrupt.sum()}; predictor warned before "
          + ", ".join(f"{(x >= 10).sum()}" for x in v) + " of them (seeds 0-2), median lead of those "
          f"{np.median(v[v >= 10]):.0f} ms")
    for k, v in out.items():
        v = np.array(v)
        print(f"  {k}: warned >= 10 / 50 / 100 / 200 ms before the loss: "
              + " / ".join(f"{100 * (v >= m).mean():.0f} %" for m in (10, 50, 100, 200)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=-5.0)
    ap.add_argument("--detect-ms", type=int, default=10)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    sp = D.load_split("test_cars")
    rows, n_drop, n_deep_drop, late = [], 0, 0, []
    for run in (0, 1):
        d = sp.runs[run]
        snr = d["best_snr"].astype(float)
        for u in range(snr.shape[1]):
            low = snr[:, u] < a.thr
            drop, obs = d["drop"][:, u].astype(bool), d["obs_drop"][:, u].astype(bool)
            on = np.flatnonzero(np.diff(drop.astype(int)) == 1) + 1
            for o in on[on >= 100]:
                e = o + np.argmin(drop[o:]) if not drop[o:].all() else len(drop)
                n_drop += 1
                n_deep_drop += bool(low[o:e].any())
            for f in np.flatnonzero(np.diff(low.astype(int)) == 1) + 1:
                if f < 100:
                    continue
                # start of the observed-drop episode that is active at f (or the next one)
                if obs[f]:
                    s = f - np.argmin(obs[:f + 1][::-1]) + 1 if not obs[:f + 1].all() else 0
                else:
                    nx = np.flatnonzero(obs[f:])
                    s = f + nx[0] if len(nx) else len(obs)
                same = np.flatnonzero(low[:f])
                rows.append(dict(run=run, ue=u, t=int(f * 10), lead_ms=int((f - s) * 10),
                                 snr_before=round(float(snr[f - 1, u]), 1), snr_at=round(float(snr[f, u]), 1),
                                 since_prev_low_ms=int((f - same[-1]) * 10) if len(same) else -1,
                                 len_ms=int((np.argmin(low[f:]) if not low[f:].all() else len(low) - f) * 10)))
    lead = np.array([r["lead_ms"] for r in rows])
    print(f"drops {n_drop}, of which reach < {a.thr:+.0f} dB: {n_deep_drop}; deep-fade onsets {len(rows)}")
    print("observed flag -> outage lead [ms]:", sorted(lead.tolist()))
    print(f"lead > {a.detect_ms} ms (reactive in time): {np.mean(lead > a.detect_ms) * 100:.0f} %, "
          f"median {np.median(lead):.0f} ms")
    predictor_leads(a.thr)
    if a.verbose:
        for r in rows:
            print(r)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(n_drop=n_drop, n_deep_drop=n_deep_drop, fades=rows), open(os.path.join(OUT, "why_reactive.json"), "w"))


if __name__ == "__main__":
    main()
