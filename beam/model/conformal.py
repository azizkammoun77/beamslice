#!/usr/bin/env python3
"""Split-conformal prediction for the stage-2 winner, calibrated on val (canyon) only.

Drop (per horizon), alpha = 0.1, two variants:
  * marginal: score 1 - p(true class), one quantile -> sets {0}, {1} or {0, 1};
  * class-conditional (Mondrian): one quantile per true class, so coverage holds for
    drops (y = 1) separately: rare positives cannot hide behind the many negatives.
Serving SNR at t+h: interval prediction +- q, q = conformal quantile of |residual| on val.
Coverage and set size / interval width are reported per split (all samples and onset
subset), as they come: under scene shift (val_shift, val_gen, test_*) coverage is not
guaranteed and any under-coverage is reported, never recalibrated on the test scene.
Exchangeability caveat: val samples are consecutive 10 ms steps of 24 UE-runs, so the
calibration set is strongly autocorrelated; the guarantee is approximate even on val.

  ~/venvs/ns3ml/bin/python beam/model/conformal.py --tag cnngru [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys

THREADS = 6
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import seq as Q  # noqa: E402
import stage2 as S2  # noqa: E402
from stage1 import OUT, log, mean_std  # noqa: E402

ALPHA = 0.1


def cq(scores, alpha=ALPHA):
    """Conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(s[min(k, n) - 1]) if n else float("inf")


def drop_sets(p, q_by_class):
    """Prediction sets as two bool columns (0 in set, 1 in set) for scores 1 - p_y."""
    return np.stack([(p <= q_by_class[0]), (1 - p <= q_by_class[1])], 1)


def set_stats(sets, y):
    cover = sets[np.arange(len(y)), y.astype(int)]
    size = sets.sum(1)
    pos, neg = y == 1, y == 0
    return dict(coverage=float(cover.mean()),
                coverage_pos=float(cover[pos].mean()) if pos.any() else float("nan"),
                coverage_neg=float(cover[neg].mean()) if neg.any() else float("nan"),
                size=float(size.mean()), frac_empty=float((size == 0).mean()),
                frac_both=float((size == 2).mean()), n=int(len(y)), prevalence=float(y.mean()))


def calibrate(p, y):
    s = np.where(y == 1, 1 - p, p)                   # score of the true class
    q = cq(s)
    return dict(marginal={0: q, 1: q},
                mondrian={0: cq(s[y == 0]), 1: cq(s[y == 1])})


def run_seed(net, S, absolute):
    pred = {n: S2.predict(net, *S[n], absolute) for n in S["eval"]}
    sp_val = S["val"][0]
    out = {}
    for j, h in enumerate(D.HORIZONS_MS):
        yv = sp_val.targets(h)["drop"]
        qs = calibrate(pred["val"][0][:, j], yv)
        q_snr = cq(np.abs(sp_val.targets(h)["serving_snr"] - pred["val"][2][:, j]))
        for n in S["eval"]:
            sp = S[n][0]
            tg, dn = sp.targets(h), sp.drop_now()
            p, sv = pred[n][0][:, j], pred[n][2][:, j]
            r = {}
            for variant, qv in qs.items():
                sets = drop_sets(p, qv)
                r[variant] = {sub: set_stats(sets[m], tg["drop"][m])
                              for sub, m in (("all", np.ones_like(dn, bool)), ("onset", dn == 0))}
                r[variant]["q"] = {str(k): v for k, v in qv.items()}
            err = np.abs(tg["serving_snr"] - sv)
            r["serving_snr"] = dict(q_db=q_snr, width_db=2 * q_snr,
                                    coverage=float((err <= q_snr).mean()))
            out.setdefault(n, {})[h] = r
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="stage-2 run tag (models/stage2_<tag>_seed*.pt)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    meta = json.load(open(os.path.join(a.out, f"stage2_{a.tag}.json")))["meta"]
    S = S2.load_all(False, meta["absolute"])
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if meta["absolute"] else 0)
    per = []
    for seed in a.seeds:
        net = S2.Net(meta["model"], f_in, meta.get("n_ue"))
        net.load_state_dict(torch.load(os.path.join(a.out, "models",
                                                    f"stage2_{a.tag}_seed{seed}.pt"),
                                       map_location="cpu"))
        net.to(S2.DEVICE)
        per.append(run_seed(net, S, meta["absolute"]))
        log(f"conformal seed {seed} done")
    R = {n: {h: mean_std([r[n][h] for r in per]) for h in D.HORIZONS_MS} for n in S["eval"]}
    json.dump(dict(tag=a.tag, alpha=ALPHA, seeds=a.seeds, calibration="val", results=R),
              open(os.path.join(a.out, f"stage2_conformal_{a.tag}.json"), "w"), indent=1,
              default=float)
    print(f"\nalpha {ALPHA}: coverage (target {1 - ALPHA:.2f}) / drop coverage / mean set size, "
          "onset subset, mean over seeds")
    print("| split | h | marginal cov | marginal cov y=1 | size | Mondrian cov | Mondrian cov y=1 "
          "| size | SNR ±q (dB) | SNR cov |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in S["eval"]:
        for h in D.HORIZONS_MS:
            r = R[n][h]
            mg, mo = r["marginal"]["onset"], r["mondrian"]["onset"]
            print(f"| {n} | {h} | {mg['coverage']['mean']:.3f} | {mg['coverage_pos']['mean']:.3f} "
                  f"| {mg['size']['mean']:.2f} | {mo['coverage']['mean']:.3f} | "
                  f"{mo['coverage_pos']['mean']:.3f} | {mo['size']['mean']:.2f} | "
                  f"{r['serving_snr']['q_db']['mean']:.1f} | {r['serving_snr']['coverage']['mean']:.3f} |")


if __name__ == "__main__":
    main()
