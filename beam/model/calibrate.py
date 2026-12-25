#!/usr/bin/env python3
"""Per-site alarm-threshold calibration (docs/phase1-model.md §7.21).

The val-fixed thresholds overshoot their false-alarm budget on new scenes (§7.18-7.19).
Here a site calibrates its own threshold on the FIRST m seconds of one of its runs, using
only what the network observes there: the drop labels are the observable drop state
(data.process_run obs_drop: the label rule on the reported serving SNR), never the ground
truth. The threshold is the lowest one whose observed false alarms/UE-min stay within the
budget (compare2.event_curve / thr_at on the calibration segment). It is evaluated with the
ground truth on the site's OTHER runs (val_gen: 5 scenes x 2 runs, 1 run calibrates, the
other tests; munich (val_shift): 1 run calibrates, the other 5 test; every run takes a turn).

Bias-corrected variant: observed labels undercount the drops, so the observed false-alarm
rate underestimates the true one; the ratio true / observed FA at the val threshold
(measured on val, a selection split) rescales the site's target: budget / ratio.

Compared, on the same test runs: the val-fixed threshold (current method) and an oracle
threshold chosen on the test runs' ground truth (the best any threshold can do).
Score: the best ensemble (LightGBM-all + TCN-window, rank average 0.7 / 0.3, ensemble.py),
per TCN seed. Exact event metric (metrics.event_metrics), h = 100 / 200 / 300 ms.
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=2 ~/venvs/ns3ml/bin/python beam/model/calibrate.py
  ~/venvs/ns3ml/bin/python beam/model/calibrate.py --report
"""
import argparse
import copy
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import runspec  # noqa: E402

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

import data as D  # noqa: E402
import metrics as M  # noqa: E402

OUT = runspec.OUT
FA = (1.0, 5.0)
CALIB_S = (10, 20, 30, 45, 60)          # seconds of the calibration run (x 8 UEs)
MEMBERS, WEIGHTS = ("lgb_all", "tcn_win2_gen_geo"), (0.7, 0.3)
SEEDS = (0, 1, 2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class View:
    """A Split restricted to some runs (and optionally t < t_max), with optional observed
    labels; rows maps its samples to the parent split's rows (prediction order)."""

    def __init__(self, sp, runs, t_max=None, observed=False):
        m = np.isin(sp.index[:, 0], runs)
        if t_max is not None:
            m &= sp.index[:, 2] < t_max
        self.rows = np.flatnonzero(m)
        idx = sp.index[self.rows].copy()
        remap = {r: i for i, r in enumerate(runs)}
        idx[:, 0] = [remap[r] for r in idx[:, 0]]
        self.index, self.stride = idx, 1
        self.runs = []
        for r in runs:
            d = sp.runs[r]
            if observed:
                d = dict(d, drop=d["obs_drop"])
            self.runs.append(d)


def sites(name, sp):
    """{site: [run positions]} from the run attributes (val_gen: scene; munich: one)."""
    import h5py
    with h5py.File(os.path.join(D.data_root(), f"{name}.h5"), "r") as f:
        scene = [f[d["run"]].attrs.get("scene", name) for d in sp.runs]
    out = {}
    for i, s in enumerate(scene):
        out.setdefault(str(s), []).append(i)
    return out


def ensemble_scores(splits, members=MEMBERS, weights=WEIGHTS, method="rank"):
    """Ensemble score per seed and split: rank = val-CDF ranks (ensemble.val_cdf, a fixed
    lookup table from val), prob = plain probability average."""
    import ensemble as E
    lgb = "reference" if members[0] == "lgb_all" else members[0][len("lgb_"):]   # lgb_window ...
    P = E.load_preds(splits, list(SEEDS), list(members[1:]), lgb)
    R = E.val_cdf(P) if method == "rank" else P
    return {s: {n: E.combine(R, members, weights, s, [n])[n] for n in splits} for s in SEEDS}


def thr_for(view, p, k, fa):
    import compare2 as C
    pts = C.event_curve(view, k * D.DT_MS, p)
    return C.thr_at(pts, fa)


def run(members=MEMBERS, weights=WEIGHTS, method="rank"):
    import compare2 as C
    splits = ["val", "val_gen", "val_shift"]
    assert runspec.FINAL_SPLIT not in splits
    S = {n: D.load_split(n) for n in splits}
    SC = ensemble_scores(splits, members, weights, method)
    res = dict(members=list(members), weights=list(weights), method=method,
               calib_s=list(CALIB_S), cells=[])
    for s in SEEDS:
        val_thr, ratio = {}, {}
        for j, h in enumerate(D.HORIZONS_MS):
            pts = C.event_curve(S["val"][0] if isinstance(S["val"], tuple) else S["val"], h,
                                SC[s]["val"][:, j])
            val_thr[h] = {fa: C.thr_at(pts, fa) for fa in FA}
            # bias of the observed labels, measured on val: true / observed FA at val_thr
            vo = View(S["val"], list(range(len(S["val"].runs))), observed=True)
            for fa in FA:
                a = SC[s]["val"][:, j] >= val_thr[h][fa]
                f_true = M.event_metrics(S["val"], D.h_steps(h), a)["false_alarms_per_min"]
                f_obs = M.event_metrics(vo, D.h_steps(h), a)["false_alarms_per_min"]
                ratio[(h, fa)] = max(f_true, 1e-3) / max(f_obs, 1e-3)
                res.setdefault("ratio", []).append(dict(seed=s, h=h, fa=fa, true=f_true, obs=f_obs))
        for name in ("val_gen", "val_shift"):
            sp = S[name]
            for site, runs in sites(name, sp).items():
                for c in runs:
                    test = [r for r in runs if r != c]
                    tv = View(sp, test)
                    for j, h in enumerate(D.HORIZONS_MS):
                        k = D.h_steps(h)
                        pt = SC[s][name][tv.rows, j]
                        for fa in FA:
                            cell = dict(seed=s, split=name, site=site, calib_run=c, h=h, fa=fa)
                            e = M.event_metrics(tv, k, pt >= val_thr[h][fa])
                            cell["val_fixed"] = (e["event_recall"], e["false_alarms_per_min"])
                            to = thr_for(tv, pt, k, fa)       # oracle: test ground truth
                            e = M.event_metrics(tv, k, pt >= to)
                            cell["oracle"] = (e["event_recall"], e["false_alarms_per_min"])
                            for cs in CALIB_S:
                                t_max = D.WINDOW - 1 + int(cs * 1000 / D.DT_MS)
                                cv = View(sp, [c], t_max=t_max, observed=True)
                                pc = SC[s][name][cv.rows, j]
                                tc = thr_for(cv, pc, k, fa)
                                e = M.event_metrics(tv, k, pt >= tc)
                                cell[f"site_{cs}s"] = (e["event_recall"], e["false_alarms_per_min"])
                                tc = thr_for(cv, pc, k, fa / ratio[(h, fa)])   # bias-corrected
                                e = M.event_metrics(tv, k, pt >= tc)
                                cell[f"corr_{cs}s"] = (e["event_recall"], e["false_alarms_per_min"])
                            res["cells"].append(cell)
                log(f"seed {s} {name}: {len(res['cells'])} cells")
        # munich: more local data, 1 / 2 / 3 whole calibration runs; the 3 runs after them
        # (mod 6) test, the same test set for every k
        sp, R = S["val_shift"], len(S["val_shift"].runs)
        for c in range(R):
            test = [(c + 3 + i) % R for i in range(3)]
            tv = View(sp, test)
            for j, h in enumerate(D.HORIZONS_MS):
                k = D.h_steps(h)
                pt = SC[s]["val_shift"][tv.rows, j]
                for fa in FA:
                    cell = dict(seed=s, split="val_shift_multi", site="munich", calib_run=c, h=h, fa=fa)
                    e = M.event_metrics(tv, k, pt >= val_thr[h][fa])
                    cell["val_fixed"] = (e["event_recall"], e["false_alarms_per_min"])
                    e = M.event_metrics(tv, k, pt >= thr_for(tv, pt, k, fa))
                    cell["oracle"] = (e["event_recall"], e["false_alarms_per_min"])
                    for nr in (1, 2, 3):
                        cv = View(sp, [(c + i) % R for i in range(nr)], observed=True)
                        tc = thr_for(cv, SC[s]["val_shift"][cv.rows, j], k, fa / ratio[(h, fa)])
                        e = M.event_metrics(tv, k, pt >= tc)
                        cell[f"corr_{60 * nr}s"] = (e["event_recall"], e["false_alarms_per_min"])
                    res["cells"].append(cell)
        log(f"seed {s} munich multi-run done")
    return res


def report(path):
    res = json.load(open(path))
    C = res["cells"]
    keys = (["val_fixed"] + [f"site_{cs}s" for cs in res["calib_s"]]
            + [f"corr_{cs}s" for cs in res["calib_s"]] + ["oracle"])
    if "ratio" in res:
        for fa in (1.0, 5.0):
            r = [x for x in res["ratio"] if x["fa"] == fa]
            print(f"val, budget {fa:g}: true FA {np.mean([x['true'] for x in r]):.2f} vs observed-label "
                  f"FA {np.mean([x['obs'] for x in r]):.2f} per UE-min at the val threshold")
    lab = {"val_fixed": "val-fixed", "oracle": "oracle (test labels)"}
    print("Recall % / realized FA per UE-min on the site's other runs, mean over sites, "
          "calibration runs and 3 seeds; h = 100 / 200 / 300 ms\n")
    for name in ("val_gen", "val_shift", "val_shift_multi"):
        for fa in (1.0, 5.0):
            print(f"\n{name}, budget {fa:g} FA/UE-min\n")
            print("| threshold | recall % | FA/UE-min | FA within budget (cells %) |")
            print("|---|---|---|---|")
            ks = (["val_fixed", "corr_60s", "corr_120s", "corr_180s", "oracle"]
                  if name == "val_shift_multi" else keys)
            for k in ks:
                rr, ff, ok = [], [], []
                for h in D.HORIZONS_MS:
                    cc = [c for c in C if c["split"] == name and c["fa"] == fa and c["h"] == h]
                    rr.append(np.nanmean([c[k][0] for c in cc]) * 100)
                    ff.append(np.nanmean([c[k][1] for c in cc]))
                    ok += [c[k][1] <= fa * 1.0001 for c in cc]
                cs = k.split("_")[1][:-1] if "_" in k and k[-1] == "s" else ""
                name_k = lab.get(k, (f"site, first {cs} s of 1 run" if k.startswith("site_")
                                     else f"site + val bias correction, {cs} s"))
                print(f"| {name_k} | " + " / ".join(f"{x:.0f}" for x in rr) + " | "
                      + " / ".join(f"{x:.1f}" for x in ff) + f" | {100 * np.mean(ok):.0f} % |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--members", nargs="+", default=list(MEMBERS))
    ap.add_argument("--weights", type=float, nargs="+", default=list(WEIGHTS))
    ap.add_argument("--method", choices=["rank", "prob"], default="rank")
    ap.add_argument("--name", default="site", help="output: OUT/calibrate_<name>.json")
    a = ap.parse_args(argv)
    path = os.path.join(OUT, f"calibrate_{a.name}.json")
    if not a.report:
        res = run(a.members, a.weights, a.method)
        json.dump(res, open(path, "w"), indent=1)
        log(f"wrote {path}")
    report(path)


if __name__ == "__main__":
    main()
