#!/usr/bin/env python3
"""Phase 1.4 stage 1: baselines (no learning) and LightGBM, evaluated per split/horizon.

Every choice (slope window, thresholds, hyperparameters, early stopping, top-k) uses
val only; the test splits are only evaluated. Results go to
experiments/results/phase1_4/ (gitignored).

  ~/venvs/ns3ml/bin/python beam/model/stage1.py [--quick]
"""
import argparse
import csv
import json
import os
import sys
import time

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 6))   # local rule: at most 6
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import features as F  # noqa: E402
import metrics as M  # noqa: E402

SEEDS = (0, 1, 2)
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "results", "phase1_4")
SLOPE_WINDOWS = (10, 20)          # 100 / 200 ms
BLOCK_GRID = [dict(num_leaves=nl, min_child_samples=mc) for nl in (15, 63) for mc in (50, 300)]
TOPK_CHOICES = (4, 8, 12)
BASE = dict(learning_rate=0.05, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
            num_threads=THREADS, verbose=-1)
ROUNDS, PATIENCE = 2000, 100


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# --------------------------------------------------------------------------- #
def prepare(names, max_runs=None):
    S = {}
    for n in names:
        t0 = time.time()
        sp = D.load_split(n, max_runs=max_runs)
        X, fn = F.split_features(sp)
        S[n] = dict(split=sp, X=X, names=fn, drop_now=sp.drop_now(),
                    tg={h: sp.targets(h) for h in D.HORIZONS_MS})
        log(f"{n}: {len(sp)} samples, {X.shape[1]} features ({time.time() - t0:.0f} s)")
    return S


def col(S, n, name):
    return S[n]["X"][:, S[n]["names"].index(name)]


def ranked_from_sweep(S, n, k=3):
    sp, out = S[n]["split"], []
    for r, d in enumerate(sp.runs):
        m = sp.index[:, 0] == r
        t, u = sp.index[m, 2], sp.index[m, 1]
        out.append(F.sweep_order(d["sweep_obs"][t, u], d["serving_beam"][t, u])[:, :k])
    return np.concatenate(out)


def run_eval(S, name, h, score, thr, is_prob, **kw):
    s = S[name]
    return M.evaluate(s["split"], h, s["tg"][h], s["drop_now"], score, thr, is_prob, **kw)


# --------------------------------------------------------------------------- #
def baselines(S):
    R = {"persistence": {}, "obs_persistence": {}, "slope_rule": {}, "last_sweep": {}}
    never = {sub: {"f1": np.inf, "fpr": np.inf} for sub in M.SUBSETS}
    for n in D.EVAL_SPLITS:
        for k in R:
            R[k].setdefault(n, {})
    choice = {}
    for h in D.HORIZONS_MS:
        # slope window: best onset PR-AUC on val
        best = None
        for w in SLOPE_WINDOWS:
            sc = -col(S, "val", f"slope_{w}")
            m = S["val"]["drop_now"] == 0
            from sklearn.metrics import average_precision_score
            ap = average_precision_score(S["val"]["tg"][h]["drop"][m], sc[m])
            if best is None or ap > best[0]:
                best = (ap, w)
        w = best[1]
        choice[f"slope_window_{h}"] = w * 10
        vy, vnow = S["val"]["tg"][h]["drop"], S["val"]["drop_now"]
        thr_slope = M.fit_thresholds(vy, -col(S, "val", f"slope_{w}"), vnow)
        thr_obs = M.fit_thresholds(vy, col(S, "val", "obs_drop_now"), vnow)
        for n in D.EVAL_SPLITS:
            N = len(S[n]["split"])
            sb = col(S, n, "beam").astype(np.int64)[:, None]
            R["persistence"][n][h] = run_eval(
                S, n, h, np.zeros(N), never, True, ranked=sb,
                serving_pred=col(S, n, "serving"), best_pred=col(S, n, "sweep_top1"))
            R["last_sweep"][n][h] = run_eval(
                S, n, h, np.zeros(N), never, True, ranked=ranked_from_sweep(S, n),
                serving_pred=col(S, n, "serving"), best_pred=col(S, n, "sweep_top1"))
            R["obs_persistence"][n][h] = run_eval(S, n, h, col(S, n, "obs_drop_now"), thr_obs, True)
            R["slope_rule"][n][h] = run_eval(S, n, h, -col(S, n, f"slope_{w}"), thr_slope, False)
        log(f"baselines h={h}: slope window {w * 10} ms")
    return R, choice


# --------------------------------------------------------------------------- #
def lgb_fit(params, Xtr, ytr, Xva, yva, seed, objective):
    import lightgbm as lgb
    p = dict(BASE, **params, objective=objective, seed=seed, bagging_seed=seed,
             feature_fraction_seed=seed, deterministic=True, force_row_wise=True)
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr, free_raw_data=False)
    return lgb.train(p, dtr, ROUNDS, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])


def lgb_blockage(S, seeds):
    from sklearn.metrics import average_precision_score
    R, choice = {}, {}
    Xtr, Xva = S["train"]["X"], S["val"]["X"]
    vnow = S["val"]["drop_now"]
    for h in D.HORIZONS_MS:
        ytr, yva = S["train"]["tg"][h]["drop"], S["val"]["tg"][h]["drop"]
        best = None
        for g in BLOCK_GRID:
            b = lgb_fit(g, Xtr, ytr, Xva, yva, seeds[0], "binary")
            p = b.predict(Xva, num_iteration=b.best_iteration)
            ap = average_precision_score(yva[vnow == 0], p[vnow == 0])
            log(f"  lgb drop h={h} {g}: val onset PR-AUC {ap:.4f} ({b.best_iteration} it)")
            if best is None or ap > best[0]:
                best = (ap, g)
        choice[f"drop_params_{h}"] = best[1]
        for seed in seeds:
            b = lgb_fit(best[1], Xtr, ytr, Xva, yva, seed, "binary")
            pv = b.predict(Xva, num_iteration=b.best_iteration)
            thr = M.fit_thresholds(yva, pv, vnow)
            for n in D.EVAL_SPLITS:
                p = pv if n == "val" else b.predict(S[n]["X"], num_iteration=b.best_iteration)
                R.setdefault(n, {}).setdefault(h, []).append(run_eval(S, n, h, p, thr, True))
            if seed == seeds[0]:
                imp = b.feature_importance("gain")
                top = np.argsort(-imp)[:10]
                choice[f"drop_top_features_{h}"] = [S["train"]["names"][i] for i in top]
        log(f"lgb drop h={h}: {best[1]}")
    return R, choice


def lgb_beam_and_snr(S, seeds):
    R, choice = {}, {}
    # top-k: smallest k whose val coverage of the true future beam is >= 99 %
    # (or the largest choice); coverage needs no training
    cov = {}
    for k in TOPK_CHOICES:
        rk = ranked_from_sweep(S, "val", k)
        cov[k] = float(np.mean([(rk == S["val"]["tg"][h]["beam"][:, None]).any(1).mean()
                                for h in D.HORIZONS_MS]))
    k = next((k for k in TOPK_CHOICES if cov[k] >= 0.99), TOPK_CHOICES[-1])
    choice["beam_topk"], choice["beam_topk_val_coverage"] = k, cov
    C = {n: F.candidates(S[n]["split"], S[n]["X"], S[n]["names"], k) for n in S}
    params = dict(num_leaves=63, min_child_samples=100)
    for h in D.HORIZONS_MS:
        lab = {n: (C[n][1] == S[n]["tg"][h]["beam"][:, None]).ravel().astype(np.int8) for n in S}
        reg = {}
        for tgt, base in (("serving_snr", "serving"), ("best_snr", "sweep_top1")):
            reg[tgt] = {n: S[n]["tg"][h][tgt] - col(S, n, base) for n in S}
        for seed in seeds:
            b = lgb_fit(params, C["train"][0], lab["train"], C["val"][0], lab["val"], seed, "binary")
            rs = {}
            for tgt in reg:
                rs[tgt] = lgb_fit(params, S["train"]["X"], reg[tgt]["train"], S["val"]["X"],
                                  reg[tgt]["val"], seed, "regression_l1")
            for n in D.EVAL_SPLITS:
                sc = b.predict(C[n][0], num_iteration=b.best_iteration).reshape(-1, k)
                order = np.argsort(-sc, axis=1, kind="stable")
                ranked = np.take_along_axis(C[n][1], order, 1)
                serving = col(S, n, "serving") + rs["serving_snr"].predict(
                    S[n]["X"], num_iteration=rs["serving_snr"].best_iteration)
                best = col(S, n, "sweep_top1") + rs["best_snr"].predict(
                    S[n]["X"], num_iteration=rs["best_snr"].best_iteration)
                tg = S[n]["tg"][h]
                R.setdefault(n, {}).setdefault(h, []).append(dict(
                    beam=M.beam_metrics(tg["beam"], ranked, tg["beam_snr"]),
                    serving_snr_mae_db=M.mae(tg["serving_snr"], serving),
                    best_snr_mae_db=M.mae(tg["best_snr"], best)))
        log(f"lgb beam/snr h={h} (top-{k})")
    return R, choice


# --------------------------------------------------------------------------- #
def mean_std(runs):
    """List of identical nested dicts -> same structure with {'mean','std'} leaves."""
    if isinstance(runs[0], dict):
        return {k: mean_std([r[k] for r in runs]) for k in runs[0]}
    a = np.array(runs, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std())}


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def flat_rows(R):
    rows = []
    for model, bys in R.items():
        for split, byh in bys.items():
            for h, met in byh.items():
                def walk(d, pre):
                    for k, v in d.items():
                        if isinstance(v, dict) and set(v) == {"mean", "std"}:
                            rows.append(dict(model=model, split=split, h_ms=h,
                                             metric=pre + k, mean=v["mean"], std=v["std"]))
                        elif isinstance(v, dict):
                            walk(v, pre + k + ".")
                        else:
                            rows.append(dict(model=model, split=split, h_ms=h,
                                             metric=pre + k, mean=v, std=0.0))
                walk(met, "")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 run per split, 1 seed (smoke test)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    seeds = SEEDS[:1] if a.quick else SEEDS
    t0 = time.time()
    S = prepare(D.SPLITS, max_runs=1 if a.quick else None)
    R, choices = baselines(S)
    rb, cb = lgb_blockage(S, seeds)
    rbs, cbs = lgb_beam_and_snr(S, seeds)
    lg = {n: {h: merge(mean_std(rb[n][h]), mean_std(rbs[n][h])) for h in rb[n]} for n in rb}
    R = {k: {n: {h: mean_std([m]) for h, m in v.items()} for n, v in byn.items()}
         for k, byn in R.items()}
    R["lightgbm"] = lg
    choices.update(cb, **cbs)
    meta = dict(seeds=list(seeds), quick=a.quick, threads=THREADS, seconds=time.time() - t0,
                choices=choices, n_samples={n: len(S[n]["split"]) for n in S},
                floor=dict(detect_db=D.DETECT_DB, floor_db=D.FLOOR_DB, quant_db=D.QUANT_DB),
                sweep_ms=D.SWEEP_MS, n_features=len(S["train"]["names"]),
                features=S["train"]["names"])
    tag = "stage1_quick" if a.quick else "stage1"
    with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
        json.dump(dict(meta=meta, results=R), f, indent=1, default=float)
    rows = flat_rows(R)
    with open(os.path.join(a.out, f"{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log(f"wrote {tag}.json/.csv ({time.time() - t0:.0f} s)")
    if not a.quick:
        import tracking
        tracking.log_summary(f"{tag}.json", R, meta, ["train"])


if __name__ == "__main__":
    main()
