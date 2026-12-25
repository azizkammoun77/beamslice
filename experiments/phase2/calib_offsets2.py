#!/usr/bin/env python3
"""Two-gNB calibration offsets and verification (sim/beamslice-2gnb, docs/phase2-design.md §8).

Per link (slot, gnb): offset = median ns-3 DL SINR in a run WITHOUT the trace - the trace's
unblocked level ref (gNB 1's, for both links: the exporter writes g2att = ref - SNR_gNB2), so
that the trace + offset make the ns-3 SINR follow the absolute Sionna SNR of that link.
The traced UEs are static and LOS in ns-3 (--fixedGeometry), so one offset per link holds for
the whole window (the phase-2 per-run median was off by up to ~20 dB for moving UEs).

  offsets: python calib_offsets2.py offsets --sinr sinr_calib_run1.csv --trace T.csv --out off.csv
  verify:  python calib_offsets2.py verify  --sinr sinr_dupall_run1.csv --trace T.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
N_SLOT, N_U = 6, 6


def load_trace(path):
    """Absolute target SNR per link and the gNB-1 label: ref - att, ref = gNB 1's unblocked
    Sionna level of the slot (calib_offsets.trace_levels, the same runs as the exporter)."""
    from calib_offsets import trace_levels
    ref, _, _ = trace_levels("test_cars", [0, 1])
    tr = pd.read_csv(path)
    tgt, lab = {}, {}
    for k in range(2 * N_SLOT):
        tgt[(k, 0)] = ref[k] - tr[f"att{k}"].values
        lab[(k, 0)] = tr[f"drop{k}"].values
    for u in range(N_U):
        tgt[(u, 1)] = ref[u] - tr[f"g2att{u}"].values
        lab[(u, 1)] = tr[f"drop{u}"].values   # gNB-1 label (for reference)
    return ref, tgt, lab


def link_of(df):
    slot = df.ue.astype(int) + np.where(df.slice == "URLLC", 0, N_SLOT)
    return list(zip(slot, df.gnb.astype(int)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["offsets", "verify"])
    ap.add_argument("--sinr", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--trace-offset-ms", type=float, default=2000)
    ap.add_argument("--app-start-ms", type=float, default=300)
    a = ap.parse_args()
    s = pd.read_csv(a.sinr)
    s = s[s.t_ms >= a.app_start_ms].copy()
    s["link"] = link_of(s)
    ref, tgt, lab = load_trace(a.trace)
    if a.cmd == "offsets":
        # the loss model subtracts att + offset: SINR(t) = SINR0 - att - offset = ref - att
        med = s.groupby("link").sinr_db.median()
        rows = [dict(slot=k, gnb=g, offset_db=float(med[(k, g)] - ref[k]))
                for (k, g) in tgt if (k, g) in med.index]
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print("offsets (ns-3 SINR without trace - ref, dB):",
              " ".join(f"{r['slot']}/{r['gnb']}:{r['offset_db']:+.1f}" for r in rows))
        return
    # verify: ns-3 SINR(t) vs the absolute target ref - att(t) of each link
    s["step"] = ((s.t_ms + a.trace_offset_ms) // 10).astype(int)
    g = s.groupby(["link", "step"]).sinr_db.mean().reset_index()
    rows = []
    for (k, gn), x in g.groupby("link"):
        if len(x) < 10 or (k, gn) not in tgt:
            continue
        t = tgt[(k, gn)][x.step.values]
        bl = lab[(k, gn)][x.step.values] == 1
        err = x.sinr_db.values - t
        rows.append(dict(slot=k, gnb=gn, n=len(x),
                         corr=float(np.corrcoef(x.sinr_db.values, t)[0, 1]) if t.std() > 0 else np.nan,
                         med_abs_err=float(np.median(np.abs(err))), p95_abs_err=float(np.percentile(np.abs(err), 95)),
                         max_abs_err=float(np.max(np.abs(err)))))
    df = pd.DataFrame(rows)
    print(df.round(2).to_string(index=False))
    print(f"median |err| {df.med_abs_err.median():.2f} dB, worst link p95 {df.p95_abs_err.max():.2f} dB")
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
