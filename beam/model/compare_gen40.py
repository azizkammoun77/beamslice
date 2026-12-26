#!/usr/bin/env python3
"""20 vs 40 generated training scenes for the frozen recipe (docs/phase1-model.md §7.28).

Same recipe, no new tuning: per seed p = 0.6 * LightGBM-window + 0.4 * hybrid TCN; the only
change is the training data (train + train_gen [+ train_gen2]). Selection metric: the
corrected rule (geometric mean over val / val_gen / val_shift of the onset normalized AP,
mean over horizons).
Decision rule, fixed before the 40-scene scores were computed: keep the 40-scene model only
if (mean gain over seeds) > max(seed std of the 20-scene model, seed std of the 40-scene
model). test_etoile / test_cars / test_seen are reported only. test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/compare_gen40.py
"""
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
import ensemble as E  # noqa: E402

SEEDS = [0, 1, 2]
W = [0.6, 0.4]
NET = {"_gen": "tcn_win2_handabs_gen_geo", "_gen40": "tcn_win2_handabs_gen40_geo"}


def net_predictions(tag, S):
    """CPU predictions of the Kaggle checkpoints (cached), as compare2.predictions."""
    import compare2 as C
    import seq as Q
    path = os.path.join(runspec.OUT, "models", f"stage2_{tag}_seed0.config.json")
    cfg = json.load(open(path))
    if all(os.path.exists(os.path.join(runspec.OUT, "preds", f"stage2_{tag}_seed{s}.npz")) for s in SEEDS):
        return
    Sx = {n: (sp, Q.Bank([sp])) for n, sp in S.items()}
    Sx["eval"] = list(S)
    C.predictions(tag, SEEDS, Sx, cfg)


def main():
    sel = D.available(runspec.SELECT_SPLITS)
    splits = sel + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in splits
    S = {n: D.load_split(n) for n in splits}
    T = {n: ([sp.targets(h)["drop"] for h in D.HORIZONS_MS], sp.drop_now() == 0) for n, sp in S.items()}
    res = {}
    for suf, tag in NET.items():
        net_predictions(tag, S)
        P = E.load_preds(splits, SEEDS, [tag], "window", suffix=suf)
        L = list(P)[0]
        for name, w in (("lgb_window", (1, 0)), ("tcn_window", (0, 1)), ("ensemble 0.6/0.4", W)):
            per = [E.scores(T, E.combine(P, [L, tag], w, s, splits)) for s in SEEDS]
            res[f"{name}{suf}"] = dict(per_split={n: [x[n] for x in per] for n in splits},
                                       geo=[runspec.combine({n: x[n] for n in sel}) for x in per])
    a, b = (np.array(res[f"ensemble 0.6/0.4{s}"]["geo"]) for s in ("_gen", "_gen40"))
    gain, spread = float(b.mean() - a.mean()), float(max(a.std(), b.std()))
    res["decision"] = dict(gain=gain, spread=spread, per_seed=(b - a).tolist(), keep_gen40=bool(gain > spread))
    json.dump(res, open(os.path.join(runspec.OUT, "compare_gen40.json"), "w"), indent=1)
    f = lambda v: f"{np.mean(v):.3f}"  # noqa: E731
    print("| model | scenes | " + " | ".join(splits) + " | corrected (geometric) |")
    print("|---" * (len(splits) + 3) + "|")
    for name in ("lgb_window", "tcn_window", "ensemble 0.6/0.4"):
        for suf, k in (("_gen", 20), ("_gen40", 40)):
            r = res[name + suf]
            print(f"| {name} | {k} | " + " | ".join(f(r["per_split"][n]) for n in splits)
                  + f" | **{np.mean(r['geo']):.4f} ± {np.std(r['geo']):.4f}** |")
    print(f"\ngain {gain:+.4f}, seed spread {spread:.4f}, per seed "
          + " ".join(f"{x:+.4f}" for x in b - a) + f" -> keep 40 scenes: {gain > spread}")


if __name__ == "__main__":
    main()
