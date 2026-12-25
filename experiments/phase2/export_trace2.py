#!/usr/bin/env python3
"""Two-gNB trace for ns-3 (sim/beamslice-2gnb, docs/phase2-design.md §8).

Same columns as export_trace.py (gNB 1: att, drop, obs for URLLC slots 0-5 = test_cars run 0
UEs 0-5 and eMBB slots 6-11 = run 1 UEs 0-5), plus, for the URLLC slots:
  g2att<i>  gNB-2 attenuation: ref_i - best_snr_gNB2(t), with gNB 1's unblocked level ref_i
            (so the same per-link calibration offset maps both links to absolute SNR);
            from second_gnb.py trace --every 1 --only opp_x0 (steps outside it: 70 dB);
  warn<i>   the frozen phase-1 model's alarm at horizon 200 ms (one file per model seed s):
            score >= threshold, the threshold set by per-site calibration exactly as in the
            final-exam protocol, on test_cars run 2 (not replayed in ns-3): its first 60 s,
            observed drop labels, budget 5 FA/UE-min divided by the frozen val bias ratio.
test_cars is a dev test split: used here only to replay, nothing is selected on it.

  BEAMSLICE_THREADS=2 ~/venvs/ns3ml/bin/python experiments/phase2/export_trace2.py \
      --out-dir experiments/phase2/traces
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "beam", "model"))
import final_exam as FE  # noqa: E402  (sets the thread env before numpy users)
import calibrate as Cal  # noqa: E402
import data as D  # noqa: E402
import metrics as M  # noqa: E402
import runspec  # noqa: E402

N_SLOT = 6
H_MS = 200
FA_BUDGET = 5.0
RES = os.path.join(HERE, "..", "results", "phase2", "second_gnb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--calib-run", type=int, default=2)
    ap.add_argument("--pos", default="opp_x0", help="gNB-2 position (second_gnb.POSITIONS)")
    a = ap.parse_args()
    sp = D.load_split("test_cars")
    assert "test_cars" not in runspec.TRAIN_SPLITS + ["train_gen2"]
    T = sp.runs[0]["best_snr"].shape[0]
    z = np.load(os.path.join(RES, f"test_cars_run0_every1_{a.pos}_0-1400.npz"))
    names = list(z["names"])
    s2 = z["snr"][names.index(a.pos)]                   # [steps, U]
    steps = z["steps"]

    base_cols, refs = [], []
    for run in (0, 1):
        d = sp.runs[run]
        for u in range(N_SLOT):
            best = d["best_snr"][:, u].astype(np.float64)
            lab = d["drop"][:, u]
            ref = np.median(best[lab == 0])
            refs.append(ref)
            base_cols.append((np.clip(ref - best, -10, 70), lab.astype(int), d["obs_drop"][:, u].astype(int)))
    g2 = np.full((T, N_SLOT), 70.0)
    for u in range(N_SLOT):
        g2[steps, u] = np.clip(refs[u] - s2[:, u], -10, 70)

    # predictor alarms, per model seed
    cache = os.path.join(RES, "pred_test_cars_frozen.npz")
    if os.path.exists(cache):
        zc = np.load(cache)
        P = {s: zc[f"seed{s}"] for s in FE.MODEL["seeds"]}
    else:
        P = FE.predict_split(sp)
        np.savez_compressed(cache, **{f"seed{s}": P[s] for s in P})
    fr = json.load(open(FE.FROZEN))
    j = D.HORIZONS_MS.index(H_MS)
    k = D.h_steps(H_MS)
    idx = sp.index                                         # rows: (run, ue, t)
    info = {}
    os.makedirs(a.out_dir, exist_ok=True)
    for s in FE.MODEL["seeds"]:
        p = P[s][:, j]
        fz = fr["seeds"][str(s)][str(H_MS)]
        cv = Cal.View(sp, [a.calib_run], t_max=D.WINDOW - 1 + int(FE.CALIB_S * 1000 / D.DT_MS),
                      observed=True)
        thr = Cal.thr_for(cv, p[cv.rows], k, FA_BUDGET / fz["bias_ratio"][f"{FA_BUDGET:g}"])
        warn = np.zeros((T, N_SLOT), dtype=int)
        m = (idx[:, 0] == 0) & (idx[:, 1] < N_SLOT)
        warn[idx[m, 2], idx[m, 1]] = (p[m] >= thr).astype(int)
        tv = Cal.View(sp, [0])
        e = M.event_metrics(tv, k, p[tv.rows] >= thr)
        info[s] = dict(threshold=float(thr), run0_event_recall=e["event_recall"],
                       run0_fa_per_min=e["false_alarms_per_min"])
        out = os.path.join(a.out_dir, f"test_cars_2gnb_{a.pos}_seed{s}.csv")
        with open(out, "w") as f:
            f.write("t_ms," + ",".join(f"att{i}" for i in range(2 * N_SLOT)) + ","
                    + ",".join(f"drop{i}" for i in range(2 * N_SLOT)) + ","
                    + ",".join(f"obs{i}" for i in range(2 * N_SLOT)) + ","
                    + ",".join(f"g2att{i}" for i in range(N_SLOT)) + ","
                    + ",".join(f"warn{i}" for i in range(N_SLOT)) + "\n")
            for t in range(T):
                f.write(f"{t * D.DT_MS:.0f},"
                        + ",".join(f"{c[0][t]:.2f}" for c in base_cols) + ","
                        + ",".join(str(c[1][t]) for c in base_cols) + ","
                        + ",".join(str(c[2][t]) for c in base_cols) + ","
                        + ",".join(f"{g2[t, u]:.2f}" for u in range(N_SLOT)) + ","
                        + ",".join(str(warn[t, u]) for u in range(N_SLOT)) + "\n")
        print(f"wrote {out}: threshold {thr:.4f}, run 0 event recall {e['event_recall']:.2f}, "
              f"FA {e['false_alarms_per_min']:.2f}/UE-min, alarm share {warn.mean():.3f}")
    json.dump(info, open(os.path.join(a.out_dir, f"test_cars_2gnb_{a.pos}_predictor.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
