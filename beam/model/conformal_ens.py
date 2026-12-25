#!/usr/bin/env python3
"""Split-conformal prediction sets for the final ensemble (docs/phase1-model.md §7.26).

Score: the ensemble probability p = sum_k w_k p_k of cached member predictions (ensemble.py;
default LightGBM-window + hybrid-window TCN, 0.6 / 0.4), per TCN seed. Label: the members'
target, a drop onset within (t, t+h] (data.Split.onset_within). alpha = 0.1, calibrated on
val ONLY (never on the scene evaluated):
  * marginal: nonconformity 1 - p(true class), one quantile -> sets {0}, {1} or {0, 1};
  * class-conditional (Mondrian): one quantile per true class, so coverage holds for drops
    (y = 1) separately.
Reported per split and horizon: coverage (all, y = 1, y = 0), the share of {0, 1} sets
(ambiguous) and of {1} sets (confident warnings), on the onset subset (not in drop at t).
Under scene shift (val_gen, val_shift, test_*) coverage is not guaranteed: under-coverage is
reported, not recalibrated. Exchangeability caveat as conformal.py: consecutive 10 ms steps
are autocorrelated, so even on val the guarantee is approximate. test_etoile is "dev";
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/conformal_ens.py
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import runspec  # noqa: E402

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

import data as D  # noqa: E402

OUT = runspec.OUT
ALPHA = 0.1


def cq(scores, alpha=ALPHA):
    s = np.sort(np.asarray(scores))
    k = int(np.ceil((len(s) + 1) * (1 - alpha))) - 1
    return float(s[min(max(k, 0), len(s) - 1)])


def sets_from(p, q0, q1):
    """Boolean membership of class 0 and class 1 (score 1 - p(class) <= q)."""
    return (p <= q0), ((1 - p) <= q1)


def stats(in0, in1, y):
    cov = np.where(y == 1, in1, in0)
    return dict(coverage=float(cov.mean()),
                coverage_drop=float(cov[y == 1].mean()) if (y == 1).any() else float("nan"),
                coverage_nodrop=float(cov[y == 0].mean()),
                ambiguous=float((in0 & in1).mean()), warn=float((in1 & ~in0).mean()),
                empty=float((~in0 & ~in1).mean()))


def main(argv=None):
    import ensemble as E
    ap = argparse.ArgumentParser()
    ap.add_argument("--lgb", default="window")
    ap.add_argument("--nets", nargs="+", default=["tcn_win2_handabs_gen_geo"])
    ap.add_argument("--weights", type=float, nargs="+", default=[0.6, 0.4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--name", default="final")
    a = ap.parse_args(argv)
    splits = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in splits
    S = {n: D.load_split(n) for n in splits}
    Y = {n: {h: S[n].onset_within(h) for h in D.HORIZONS_MS} for n in splits}
    DN = {n: S[n].drop_now() == 0 for n in splits}
    P = E.load_preds(splits, a.seeds, a.nets, a.lgb)
    members = [list(P)[0], *a.nets]
    res = dict(members=members, weights=a.weights, alpha=ALPHA, label="onset within (t, t+h]",
               calibration="val", cells={})
    for s in a.seeds:
        pe = E.combine(P, members, a.weights, s, splits)
        for j, h in enumerate(D.HORIZONS_MS):
            yv, pv, mv = Y["val"][h], pe["val"][:, j], DN["val"]
            yv, pv = yv[mv], pv[mv]
            score = np.where(yv == 1, 1 - pv, pv)
            qm = cq(score)
            q0, q1 = cq(pv[yv == 0]), cq(1 - pv[yv == 1])
            for n in splits:
                m = DN[n]
                y, p = Y[n][h][m], pe[n][m, j]
                for var, (a0, a1) in (("marginal", (qm, qm)), ("mondrian", (q0, q1))):
                    st = stats(*sets_from(p, a0, a1), y)
                    cell = res["cells"].setdefault(var, {}).setdefault(n, {}).setdefault(str(h), {})
                    for k, v in st.items():
                        cell.setdefault(k, []).append(v)
    path = os.path.join(OUT, f"conformal_{a.name}.json")
    json.dump(res, open(path, "w"), indent=1)
    for var in ("marginal", "mondrian"):
        print(f"\n{var} (alpha {ALPHA}, calibrated on val; coverage % all / drops / no-drops; "
              "ambiguous {0,1} %; warning {1} %), h = 100 / 200 / 300 ms\n")
        print("| split | coverage all | coverage drops | coverage no-drops | ambiguous | warning {1} |")
        print("|---|---|---|---|---|---|")
        for n in splits:
            c = res["cells"][var][n]
            f = lambda k: " / ".join(f"{100 * np.mean(c[h][k]):.1f}" for h in ("100", "200", "300"))  # noqa: E731
            lab = f"{n} (dev)" if n == "test_etoile" else n
            print(f"| {lab} | {f('coverage')} | {f('coverage_drop')} | {f('coverage_nodrop')} | "
                  f"{f('ambiguous')} | {f('warn')} |")


if __name__ == "__main__":
    main()
