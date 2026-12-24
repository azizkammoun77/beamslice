#!/usr/bin/env python3
"""Random Forest baseline on the LightGBM features (docs/phase1-model.md §7.22).

Same 62 stage-1 features (features.split_features), same training splits (train +
train_gen), one forest per horizon (drop at t+h). Settings: n_estimators 200, bootstrap
samples of 50 % per tree (CPU budget); (min_samples_leaf, max_features) chosen on seed 0
from RF_GRID by the corrected selection score (geometric mean over val / val_gen /
val_shift of the onset normalized AP, mean over horizons); then 3 seeds of the chosen
setting. Predictions are cached in OUT/preds/rf_reference<suffix>_seed<k>.npz (keys:
split names, [N, 3]) for ensemble.py / proactive.py. test_etoile is reported as dev;
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=2 ~/venvs/ns3ml/bin/python beam/model/rf_reference.py
"""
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
import features as F  # noqa: E402

OUT = runspec.OUT
RF_GRID = [(leaf, mf) for leaf in (5, 20, 50) for mf in ("sqrt", 0.33)]   # (min_samples_leaf, max_features)
N_TREES, MAX_SAMPLES = 200, 0.5
SEEDS = (0, 1, 2)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm_ap(y, p):
    from sklearn.metrics import average_precision_score
    prev = y.mean()
    return (average_precision_score(y, p) - prev) / (1 - prev)


def fit_predict(X, Y, train, evals, cfg, seed):
    from sklearn.ensemble import RandomForestClassifier
    Xtr = np.concatenate([X[n] for n in train])
    out = {n: np.zeros((len(X[n]), len(D.HORIZONS_MS)), np.float32) for n in evals}
    for j, h in enumerate(D.HORIZONS_MS):
        ytr = np.concatenate([Y[n][h] for n in train])
        leaf, mf = cfg
        rf = RandomForestClassifier(n_estimators=N_TREES, min_samples_leaf=leaf,
                                    max_features=mf, max_samples=MAX_SAMPLES,
                                    n_jobs=THREADS, random_state=seed)
        t0 = time.time()
        rf.fit(Xtr, ytr)
        for n in evals:
            out[n][:, j] = rf.predict_proba(X[n])[:, 1]
        log(f"  rf {cfg} seed {seed} h={h}: {time.time() - t0:.0f} s")
    return out


def scores(P, Y, DN, evals):
    return {n: float(np.mean([norm_ap(Y[n][h][DN[n]], P[n][DN[n], j])
                              for j, h in enumerate(D.HORIZONS_MS)])) for n in evals}


def main():
    train = runspec.train_splits()
    evals = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in evals
    X, Y, DN = {}, {}, {}
    for n in train + evals:
        sp = D.load_split(n)
        X[n], _ = F.split_features(sp)
        X[n] = X[n].astype(np.float32)
        Y[n] = {h: sp.targets(h)["drop"] for h in D.HORIZONS_MS}
        DN[n] = sp.drop_now() == 0
        log(f"features {n}: {X[n].shape}")
        del sp
    sel = D.available(D.SELECT_SPLITS)
    grid = {}
    for cfg in RF_GRID:
        P = fit_predict(X, Y, train, sel, cfg, SEEDS[0])
        sc = scores(P, Y, DN, sel)
        grid[str(cfg)] = dict(cfg=list(cfg), per_split=sc, geo=runspec.combine(sc))
        log(f"{cfg}: geo {grid[str(cfg)]['geo']:.4f} " + " ".join(f"{n} {v:.3f}" for n, v in sc.items()))
    leaf = tuple(max(grid.values(), key=lambda v: v["geo"])["cfg"])
    res = dict(features=62, n_trees=N_TREES, max_samples=MAX_SAMPLES, grid=grid, chosen=list(leaf),
               per_seed={})
    suffix = runspec.train_suffix()
    for s in SEEDS:
        P = fit_predict(X, Y, train, evals, leaf, s)
        np.savez_compressed(os.path.join(OUT, "preds", f"rf_reference{suffix}_seed{s}.npz"), **P)
        sc = scores(P, Y, DN, evals)
        res["per_seed"][s] = dict(per_split=sc, geo=runspec.combine({n: sc[n] for n in sel}))
        log(f"seed {s}: geo {res['per_seed'][s]['geo']:.4f}")
    path = os.path.join(OUT, f"stage2_rf_reference{suffix}.json")
    json.dump(res, open(path, "w"), indent=1)
    g = [v["geo"] for v in res["per_seed"].values()]
    log(f"wrote {path}: corrected score {np.mean(g):.4f} ± {np.std(g):.4f}")


if __name__ == "__main__":
    main()
