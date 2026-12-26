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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, default=-5.0)
    ap.add_argument("--detect-ms", type=int, default=10)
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
    for r in rows:
        print(r)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(n_drop=n_drop, n_deep_drop=n_deep_drop, fades=rows), open(os.path.join(OUT, "why_reactive.json"), "w"))


if __name__ == "__main__":
    main()
