#!/usr/bin/env python3
"""LightGBM references for stage-2 model selection (no new choices).

The stage-1 LightGBM (drop params chosen on val in stage 1; stage1.json) retrained on the
current training splits with all features and with relative features only (ablation.py
groups), 3 seeds, scored like stage 2 on the selection splits (and the dev-test splits):
onset PR-AUC, onset normalized AP (the stage-2 selection metric), event recall and
false alarms/min at the val max-F1 threshold. Gives the "beat LightGBM" bar for stage 2.

  ~/venvs/ns3ml/bin/python beam/model/lgb_reference.py [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys

THREADS = int(os.environ.get("BEAMSLICE_THREADS", 6))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import ablation as A  # noqa: E402
import data as D  # noqa: E402
import features as F  # noqa: E402
import metrics as M  # noqa: E402
import stage1 as S1  # noqa: E402


def prepare(names):
    S = {}
    for n in names:
        sp = D.load_split(n)
        X, fn = F.split_features(sp)
        S[n] = dict(split=sp, X=X, names=fn, drop_now=sp.drop_now(),
                    tg={h: sp.targets(h) for h in D.HORIZONS_MS})
        S1.log(f"{n}: {len(sp)} samples")
    return S


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(S1.SEEDS))
    ap.add_argument("--out", default=S1.OUT)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    p = os.path.join(S1.OUT, "stage1.json")
    if os.path.exists(p):
        choices = json.load(open(p))["meta"]["choices"]
    else:   # Kaggle: results are not in the repo; the same val-chosen params, committed
        choices = json.load(open(os.path.join(os.path.dirname(__file__),
                                              "stage1_choices.json")))["choices"]
    train = D.available(D.TRAIN_SPLITS)
    evals = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
    S = prepare(train + evals)
    names = S[train[0]]["names"]
    X_tr = np.concatenate([S[n]["X"] for n in train])
    G = A.groups(names)
    out = dict(train=train, eval=evals, results={})
    for g in ("all", "relative_only"):
        ix = [names.index(c) for c in G[g]]
        per_seed = []
        for seed in a.seeds:
            res = {}
            for h in D.HORIZONS_MS:
                y_tr = np.concatenate([S[n]["tg"][h]["drop"] for n in train])
                b = S1.lgb_fit(choices[f"drop_params_{h}"], X_tr[:, ix], y_tr,
                               S["val"]["X"][:, ix], S["val"]["tg"][h]["drop"], seed, "binary")
                pred = {n: b.predict(S[n]["X"][:, ix], num_iteration=b.best_iteration)
                        for n in evals}
                thr = M.fit_thresholds(S["val"]["tg"][h]["drop"], pred["val"],
                                       S["val"]["drop_now"])
                for n in evals:
                    s = S[n]
                    r = M.evaluate(s["split"], h, s["tg"][h], s["drop_now"], pred[n], thr, True)
                    on = s["drop_now"] == 0
                    y, p = s["tg"][h]["drop"][on], pred[n][on]
                    r["blockage"]["onset"]["norm_ap"] = ((M.average_precision_score(y, p) - y.mean())
                                                         / (1 - y.mean()))
                    res.setdefault(n, {})[h] = r
            per_seed.append(res)
            S1.log(f"{g} seed {seed}: " + "  ".join(
                f"{n} {np.mean([res[n][h]['blockage']['onset']['norm_ap'] for h in D.HORIZONS_MS]):.3f}"
                for n in evals))
        out["results"][f"lgb_{g}"] = {n: {h: S1.mean_std([r[n][h] for r in per_seed])
                                          for h in D.HORIZONS_MS} for n in evals}
    sel = D.available(D.SELECT_SPLITS)
    for k, R in out["results"].items():
        score = np.mean([R[n][h]["blockage"]["onset"]["norm_ap"]["mean"]
                         for n in sel for h in D.HORIZONS_MS])
        out.setdefault("selection_score", {})[k] = float(score)
        S1.log(f"{k}: selection score {score:.4f} over {sel}")
    tag = "lgb_reference" + ("_gen" if "train_gen" in train else "")
    json.dump(out, open(os.path.join(a.out, f"stage2_{tag}.json"), "w"), indent=1, default=float)
    S1.log(f"wrote stage2_{tag}.json")
    import tracking
    tracking.log_summary(f"stage2_{tag}.json", out["results"], dict(seeds=a.seeds), train)


if __name__ == "__main__":
    main()
