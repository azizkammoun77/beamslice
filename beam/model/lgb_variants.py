#!/usr/bin/env python3
"""LightGBM-all variants, decided in advance (docs/phase1-model.md §7.24):
1. target: exact (in drop at t+h; the reference) vs window (a drop onset in (t, t+h]; tolerance
   2 steps: negatives with an onset within 2 steps outside the window get weight 0), 3 seeds
   each, the stage-1 parameters (stage1_choices.json), early stopping on val as the reference;
2. learning curve: the better target trained on train + the first 5 / 10 / 20 generated
   scenes of train_gen (2 runs per scene), 3 seeds.
Scored by the exact onset normalized AP (the common yardstick) and the corrected rule.
Predictions cached as OUT/preds/lgb_<variant>_seed<k>.npz (keys: split names, [N, 3]).
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/lgb_variants.py targets
  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/lgb_variants.py curve --target window
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import runspec  # noqa: E402

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 4))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

import data as D  # noqa: E402
import features as F  # noqa: E402

OUT = runspec.OUT
SEEDS = (0, 1, 2)
TOL = 2
SCENES = (5, 10, 20)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def window_labels(sp, h, tol=TOL):
    """(y, w): onset in (t, t+h]; weight 0 for negatives with an onset in (t+h, t+h+tol] or
    (t-tol, t] (numpy twin of seq.window_target without stretch)."""
    k = D.h_steps(h)
    ys, ws = [], []
    for r, d in enumerate(sp.runs):
        lab = d["drop"].astype(np.int32)
        T = lab.shape[0]
        on = np.zeros_like(lab)
        on[1:] = (lab[1:] == 1) & (lab[:-1] == 0)
        cs = np.concatenate([np.zeros((1, lab.shape[1]), np.int64), np.cumsum(on, 0)])  # cs[j]: onsets < j
        m = sp.index[:, 0] == r
        u, t = sp.index[m, 1], sp.index[m, 2]
        cnt = lambda a, b: cs[np.clip(b, 0, T), u] - cs[np.clip(a, 0, T), u]  # noqa: E731  onsets in [a, b)
        pos = cnt(t + 1, t + k + 1) > 0
        near = (cnt(t + k + 1, t + k + tol + 1) > 0) | (cnt(t - tol + 1, t + 1) > 0)
        ys.append(pos.astype(np.uint8))
        ws.append(np.where(pos | ~near, 1.0, 0.0))
    return np.concatenate(ys), np.concatenate(ws)


def load(train_runs=None, train_splits=None):
    """Features and targets; train_runs: {split: run positions to keep} (learning curve);
    train_splits: the training splits (default: runspec's default training data)."""
    train = runspec.train_splits(train_splits)
    evals = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in evals
    X, Yx, Yw, Ww, DN = {}, {}, {}, {}, {}
    for n in train + evals:
        sp = D.load_split(n)
        if train_runs and n in train_runs:
            keep = train_runs[n]
            sp = D.Split(n, [sp.runs[i] for i in keep], sp.stride)
        X[n], _ = F.split_features(sp)
        X[n] = X[n].astype(np.float32)
        Yx[n] = {h: sp.targets(h)["drop"] for h in D.HORIZONS_MS}
        Yw[n], Ww[n] = {}, {}
        for h in D.HORIZONS_MS:
            Yw[n][h], Ww[n][h] = window_labels(sp, h)
        DN[n] = sp.drop_now() == 0
        log(f"features {n}: {X[n].shape}")
        del sp
    return train, evals, X, Yx, Yw, Ww, DN


def fit(X, Y, W, train, evals, seed, target, save=None):
    """save: path prefix; boosters written as <save>_h<h>.txt (best iteration)."""
    import lightgbm as lgb
    import stage1 as S1
    choices = json.load(open(os.path.join(os.path.dirname(__file__), "stage1_choices.json")))["choices"]
    Xtr = np.concatenate([X[n] for n in train])
    out = {n: np.zeros((len(X[n]), len(D.HORIZONS_MS)), np.float32) for n in evals}
    for j, h in enumerate(D.HORIZONS_MS):
        ytr = np.concatenate([Y[n][h] for n in train])
        wtr = np.concatenate([W[n][h] for n in train]) if target == "window" else None
        p = dict(S1.BASE, **choices[f"drop_params_{h}"], objective="binary", seed=seed,
                 bagging_seed=seed, feature_fraction_seed=seed, deterministic=True,
                 force_row_wise=True, num_threads=THREADS)
        dtr = lgb.Dataset(Xtr, ytr, weight=wtr, free_raw_data=False)
        dva = lgb.Dataset(X["val"], Y["val"][h], weight=W["val"][h] if target == "window" else None,
                          reference=dtr, free_raw_data=False)
        b = lgb.train(p, dtr, S1.ROUNDS, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(S1.PATIENCE, verbose=False)])
        for n in evals:
            out[n][:, j] = b.predict(X[n], num_iteration=b.best_iteration)
        if save:
            b.save_model(f"{save}_h{h}.txt", num_iteration=b.best_iteration)
        log(f"  {target} seed {seed} h={h}: {b.best_iteration} it")
    return out


def score(P, Yx, DN, evals):
    from sklearn.metrics import average_precision_score
    def nap(y, p):
        prev = y.mean()
        return (average_precision_score(y, p) - prev) / (1 - prev)
    per = {n: float(np.mean([nap(Yx[n][h][DN[n]], P[n][DN[n], j]) for j, h in enumerate(D.HORIZONS_MS)]))
           for n in evals}
    return per, runspec.combine({n: per[n] for n in D.available(D.SELECT_SPLITS)})


def run_targets(targets=("exact", "window"), train_splits=None):
    train, evals, X, Yx, Yw, Ww, DN = load(train_splits=train_splits)
    suffix = runspec.train_suffix(train_splits)      # _gen (frozen data) or _gen40
    path = os.path.join(OUT, "lgb_variants_targets.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for target in targets:
        Y, W = (Yx, None) if target == "exact" else (Yw, Ww)
        key = target if suffix == "_gen" else f"{target}{suffix}"
        res[key] = {}
        for s in SEEDS:
            P = fit(X, Y, W or {n: {h: None for h in D.HORIZONS_MS} for n in X}, train, evals, s, target,
                    save=os.path.join(OUT, "models", f"lgb_{target}{suffix}_seed{s}"))
            np.savez_compressed(os.path.join(OUT, "preds", f"lgb_{target}{suffix}_seed{s}.npz"), **P)
            per, geo = score(P, Yx, DN, evals)
            res[key][s] = dict(per_split=per, geo=geo, train_splits=train)
            log(f"{key} seed {s}: geo {geo:.4f} " + " ".join(f"{n} {v:.3f}" for n, v in per.items()))
    json.dump(res, open(path, "w"), indent=1)


def run_curve(target):
    import h5py
    with h5py.File(os.path.join(D.data_root(), "train_gen.h5"), "r") as f:
        names = sorted(k for k in f if k.startswith("run_"))
        scene = [f[k].attrs["scene"] for k in names]
    order = list(dict.fromkeys(scene))                     # scenes in file order
    res = {}
    for k in SCENES:
        keep = [i for i, s in enumerate(scene) if s in order[:k]]
        train, evals, X, Yx, Yw, Ww, DN = load({"train_gen": keep})
        Y, W = (Yx, None) if target == "exact" else (Yw, Ww)
        res[k] = {}
        for s in SEEDS:
            P = fit(X, Y, W or {n: {h: None for h in D.HORIZONS_MS} for n in X}, train, evals, s, target)
            per, geo = score(P, Yx, DN, evals)
            res[k][s] = dict(per_split=per, geo=geo, train_gen_runs=len(keep))
            log(f"{k} scenes seed {s}: geo {geo:.4f} " + " ".join(f"{n} {v:.3f}" for n, v in per.items()))
        json.dump(dict(target=target, curve=res), open(os.path.join(OUT, f"lgb_variants_curve_{target}.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["targets", "curve"])
    ap.add_argument("--target", default="window", choices=["exact", "window"])
    ap.add_argument("--only", choices=["exact", "window"], default=None,
                    help="targets: refit one target only (e.g. to save its boosters)")
    ap.add_argument("--train-splits", nargs="+", default=None, choices=runspec.ALL_TRAIN_SPLITS,
                    help="targets: training splits (default train + train_gen; with train_gen2 "
                         "the files end in _gen40)")
    a = ap.parse_args(argv)
    if a.cmd == "targets":
        run_targets((a.only,) if a.only else ("exact", "window"), a.train_splits)
    else:
        run_curve(a.target)


if __name__ == "__main__":
    main()
