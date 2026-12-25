#!/usr/bin/env python3
"""Export Sionna beam-SNR runs as per-UE attenuation traces for ns-3 (docs/phase2-design.md).

For each ns-3 UE slot (URLLC 0-5, eMBB 0-5) one trace UE of a held-out run (default:
test_cars, never a training split, never test_etoile_final):
  att_dB(t) = ref - best_snr(t), ref = median best-beam SNR over the UE's unblocked steps,
clipped to [-10, 70] dB; plus the true blockage label (drop) and the observable drop state
(obs_drop: the label rule on the reported serving SNR, what the gNB measures).
Output CSV, one row per 10 ms step: t_ms, att0..att11, drop0..drop11, obs0..obs11.

  ~/venvs/ns3ml/bin/python experiments/phase2/export_trace.py --split test_cars \
      --urllc-run 0 --embb-run 1 --out experiments/phase2/traces/test_cars_r0r1.csv
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "beam", "model"))
import data as D  # noqa: E402
import runspec  # noqa: E402

N_SLOT = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_cars")
    ap.add_argument("--urllc-run", type=int, default=0)
    ap.add_argument("--embb-run", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    assert a.split != runspec.FINAL_SPLIT and a.split not in runspec.TRAIN_SPLITS
    sp = D.load_split(a.split)
    cols, drops, obss = [], [], []
    for run in (a.urllc_run, a.embb_run):
        d = sp.runs[run]
        for u in range(N_SLOT):
            best = d["best_snr"][:, u].astype(np.float64)
            lab = d["drop"][:, u]
            ref = np.median(best[lab == 0])
            cols.append(np.clip(ref - best, -10, 70))
            drops.append(lab.astype(int))
            obss.append(d["obs_drop"][:, u].astype(int))
    T = len(cols[0])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        f.write("t_ms," + ",".join(f"att{i}" for i in range(2 * N_SLOT)) + ","
                + ",".join(f"drop{i}" for i in range(2 * N_SLOT)) + ","
                + ",".join(f"obs{i}" for i in range(2 * N_SLOT)) + "\n")
        for t in range(T):
            f.write(f"{t * D.DT_MS:.0f}," + ",".join(f"{c[t]:.2f}" for c in cols) + ","
                    + ",".join(str(x[t]) for x in drops) + "," + ",".join(str(x[t]) for x in obss) + "\n")
    dr = np.array(drops)
    print(f"wrote {a.out}: {T} steps; blocked share per slot (URLLC 0-5, eMBB 0-5): "
          + " ".join(f"{x:.2f}" for x in dr.mean(1)) + f"; runs {sp.runs[a.urllc_run]['run']}, "
          f"{sp.runs[a.embb_run]['run']}")


if __name__ == "__main__":
    main()
