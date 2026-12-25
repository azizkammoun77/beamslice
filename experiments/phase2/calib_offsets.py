#!/usr/bin/env python3
"""Phase-2 trace coupling: calibration offsets and verification (docs/phase2-design.md §2, §7).

offsets: from a calibration run WITHOUT the trace (sinr_calib_run<k>.csv), per slot
  offset = median ns-3 DL SINR of that UE - the trace's unblocked level (ref), so that
  att(t) + offset makes the ns-3 SINR follow the trace's absolute SNR ref - att(t).
verify: from a run WITH the trace, per slot: target SNR(t) = ref - att(t) vs the ns-3 DL
  SINR (mean per 10 ms step): correlation, median absolute error, and the SINR during blocked
  vs unblocked steps.

  python experiments/phase2/calib_offsets.py offsets --sinr .../sinr_calib_run1.csv --out .../offsets_run1.csv
  python experiments/phase2/calib_offsets.py verify --sinr .../sinr_static_run1.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "beam", "model"))
import data as D  # noqa: E402

N_SLOT = 6


def trace_levels(split, runs):
    """ref per slot, and per-slot target SNR / label series (10 ms steps)."""
    sp = D.load_split(split)
    ref, snr, lab = [], [], []
    for run in runs:
        d = sp.runs[run]
        for u in range(N_SLOT):
            b = d["best_snr"][:, u].astype(float)
            m = d["drop"][:, u]
            r = np.median(b[m == 0])
            ref.append(r)
            snr.append(r - np.clip(r - b, -10, 70))     # what the exporter's att reproduces
            lab.append(m.astype(int))
    return np.array(ref), np.array(snr), np.array(lab)


def slot_of(row):
    return int(row.ue) + (0 if row.slice == "URLLC" else N_SLOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["offsets", "verify"])
    ap.add_argument("--sinr", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--split", default="test_cars")
    ap.add_argument("--runs", type=int, nargs=2, default=[0, 1])
    ap.add_argument("--trace-offset-ms", type=float, default=2000)
    ap.add_argument("--app-start-ms", type=float, default=300)
    a = ap.parse_args()
    ref, snr, lab = trace_levels(a.split, a.runs)
    s = pd.read_csv(a.sinr)
    s = s[s.t_ms >= a.app_start_ms]
    s["slot"] = [slot_of(r) for r in s.itertuples()]
    if a.cmd == "offsets":
        med = s.groupby("slot").sinr_db.median()
        off = {k: float(med.get(k, ref[k]) - ref[k]) for k in range(2 * N_SLOT)}
        pd.DataFrame({"slot": list(off), "offset_db": list(off.values())}).to_csv(a.out, index=False)
        print("offsets:", " ".join(f"{k}:{v:+.1f}" for k, v in off.items()))
        return
    s["step"] = ((s.t_ms + a.trace_offset_ms) // 10).astype(int)
    g = s.groupby(["slot", "step"]).sinr_db.mean().reset_index()
    rows = []
    for k in range(2 * N_SLOT):
        x = g[g.slot == k]
        if len(x) < 10:
            continue
        tgt = snr[k][x.step.values]
        bl = lab[k][x.step.values] == 1
        err = np.abs(x.sinr_db.values - tgt)
        rows.append(dict(slot=k, n=len(x), corr=float(np.corrcoef(x.sinr_db.values, tgt)[0, 1]),
                         mae_db=float(np.median(err)),
                         ns3_unblocked=float(np.median(x.sinr_db.values[~bl])) if (~bl).any() else np.nan,
                         ns3_blocked=float(np.median(x.sinr_db.values[bl])) if bl.any() else np.nan,
                         trace_unblocked=float(np.median(tgt[~bl])) if (~bl).any() else np.nan,
                         trace_blocked=float(np.median(tgt[bl])) if bl.any() else np.nan))
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
