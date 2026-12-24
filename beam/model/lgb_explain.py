#!/usr/bin/env python3
"""Why does LightGBM-all transfer better than the TCN? (docs/phase1-model.md §7.17)

Refits LightGBM-all per horizon (the stage-1 parameters, seed 0, train + train_gen, as
compare2.lgb_predictions) and reports, per feature group:
- gain importance (training);
- SHAP: mean |contribution| (LightGBM pred_contrib) on the onset samples of each split;
- permutation importance: drop of the onset normalized AP when the group's columns are
  permuted jointly across the split's samples (mean over 3 permutations, every horizon).
Selection splits drive the conclusions; test_etoile is reported as "dev" only.
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/lgb_explain.py
"""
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
N_SHAP = 20000          # onset samples per split for SHAP
N_PERM = 3

# Interpretable groups, and what the TCN sees of each (seq.step_features)
GROUPS = {
    "abs_level": lambda n: n == "serving" or n.split("_")[0] in ("mean", "min", "max")
                           or n in ("sweep_top1", "sweep_top2", "sweep_min", "sweep_mean"),
    "beam_id": lambda n: n in ("beam", "beam_az", "beam_el"),
    "drop_state": lambda n: n in ("obs_drop_now", "serving_minus_med_20", "n_floor_100")
                            or n.startswith("serving_minus_max"),
    "serving_dyn": lambda n: n.startswith(("d_serving", "std_", "slope_")),
    "sweep_rel": lambda n: n in ("sweep_gap12", "sweep_n_detected", "serving_minus_top2",
                                 "serving_minus_sweep", "beam2_daz", "beam2_del")
                           or n.startswith(("top1_trend", "top2_trend")),
    "beam_hist": lambda n: n in ("tss_ms", "beam_changes_100", "since_beam_change"),
}
TCN_SEES = {
    "abs_level": "no (relative inputs); --absolute: yes, but shifted by the +-6 dB offset augmentation",
    "beam_id": "yes (serving-beam one-hot)",
    "drop_state": "yes (obs_drop, obs_gap scalars)",
    "serving_dyn": "yes (serving deltas over the 1 s window)",
    "sweep_rel": "yes (relative sweep map, detection mask)",
    "beam_hist": "yes (tss, new-sweep flag, one-hot history)",
}


def group_of(names):
    g = {}
    for n in names:
        k = [k for k, f in GROUPS.items() if f(n)]
        assert len(k) == 1, (n, k)
        g.setdefault(k[0], []).append(n)
    return g


def norm_ap(y, p):
    from sklearn.metrics import average_precision_score
    prev = y.mean()
    return (average_precision_score(y, p) - prev) / (1 - prev)


def main():
    import stage1 as S1
    t0 = time.time()
    train = runspec.train_splits()
    evals = D.available(D.SELECT_SPLITS) + ["test_etoile"]
    assert runspec.FINAL_SPLIT not in evals
    X, Y, DN, names = {}, {}, {}, None
    for n in train + evals:
        sp = D.load_split(n)
        X[n], names = F.split_features(sp)
        Y[n] = {h: sp.targets(h)["drop"] for h in D.HORIZONS_MS}
        DN[n] = sp.drop_now() == 0
        print(f"{time.strftime('%H:%M:%S')} features {n}: {X[n].shape}", flush=True)
        del sp
    G = group_of(names)
    gi = {k: [names.index(c) for c in v] for k, v in G.items()}
    choices = json.load(open(os.path.join(os.path.dirname(__file__), "stage1_choices.json")))["choices"]
    Xtr = np.concatenate([X[n] for n in train])
    res = dict(groups=G, tcn_sees=TCN_SEES, gain={}, shap={}, perm={}, base={}, top_gain={})
    rng = np.random.default_rng(0)
    for h in D.HORIZONS_MS:
        ytr = np.concatenate([Y[n][h] for n in train])
        b = S1.lgb_fit(choices[f"drop_params_{h}"], Xtr, ytr, X["val"], Y["val"][h], 0, "binary")
        b.save_model(os.path.join(OUT, "models", f"lgb_all_gen_h{h}.txt"),
                     num_iteration=b.best_iteration)
        gain = b.feature_importance("gain", iteration=b.best_iteration)
        tot = gain.sum()
        res["gain"][h] = {k: float(gain[ix].sum() / tot) for k, ix in gi.items()}
        order = np.argsort(-gain)[:15]
        res["top_gain"][h] = [(names[i], float(gain[i] / tot)) for i in order]
        for n in evals:
            m = np.flatnonzero(DN[n])
            Xo, yo = X[n][m], Y[n][h][m]
            p = b.predict(Xo, num_iteration=b.best_iteration)
            base = norm_ap(yo, p)
            res["base"].setdefault(n, {})[h] = float(base)
            sub = rng.choice(len(Xo), min(N_SHAP, len(Xo)), replace=False)
            c = b.predict(Xo[sub], num_iteration=b.best_iteration, pred_contrib=True)[:, :-1]
            a = np.abs(c).mean(0)
            res["shap"].setdefault(n, {})[h] = {k: float(a[ix].sum() / a.sum()) for k, ix in gi.items()}
            pm = {}
            for k, ix in gi.items():
                d = []
                for _ in range(N_PERM):
                    Xp = Xo.copy()
                    Xp[:, ix] = Xo[rng.permutation(len(Xo))][:, ix]
                    d.append(base - norm_ap(yo, b.predict(Xp, num_iteration=b.best_iteration)))
                pm[k] = float(np.mean(d))
            res["perm"].setdefault(n, {})[h] = pm
            print(f"{time.strftime('%H:%M:%S')} h={h} {n}: base {base:.3f} perm "
                  + " ".join(f"{k} {v:+.3f}" for k, v in pm.items()), flush=True)
    path = os.path.join(OUT, "lgb_explain.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
