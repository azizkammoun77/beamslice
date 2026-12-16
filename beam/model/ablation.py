#!/usr/bin/env python3
"""Stage-1 LightGBM feature-group ablation (diagnostic, seed 0, no model selection).

Onset PR-AUC per horizon on val and on test_etoile (400-402, seen during development)
for: all features; serving-SNR features only (with and without absolute levels); sweep
features only (relative); relative features only (no absolute beam index or absolute SNR
level). Tests whether the warning comes
from the serving SNR or the sweep, and whether absolute (location-like) features explain
the etoile failure.

  ~/venvs/ns3ml/bin/python beam/model/ablation.py
"""
import json
import os
import sys

THREADS = 6
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))

import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
import stage1 as S1  # noqa: E402

SPLITS = ["train", "val", "test_etoile"]
SWEEP_PREFIX = ("sweep_", "top1_trend", "top2_trend", "beam2_")
ABSOLUTE = {"serving", "beam", "beam_az", "beam_el", "sweep_top1", "sweep_top2", "sweep_min",
            "sweep_mean"} | {f"{s}_{w}" for s in ("mean", "min", "max") for w in (5, 10, 20, 50, 100)}


def groups(names):
    sweep = [n for n in names if n.startswith(SWEEP_PREFIX)]
    serving = [n for n in names if n not in sweep and n not in
               ("beam", "beam_az", "beam_el", "beam_changes_100", "since_beam_change", "tss_ms")
               and n != "serving_minus_top2" and n != "serving_minus_sweep"]
    return {"all": list(names),
            "serving_only": serving,
            "serving_relative": [n for n in serving if n not in ABSOLUTE],
            "sweep_only": [n for n in sweep if n not in ABSOLUTE],
            "relative_only": [n for n in names if n not in ABSOLUTE]}


def main():
    res = json.load(open(os.path.join(S1.OUT, "stage1.json")))
    S = S1.prepare(SPLITS)
    names = S["train"]["names"]
    G = groups(names)
    out = {"features": G, "onset_pr_auc": {}, "onset_prevalence": {}}
    for h in D.HORIZONS_MS:
        params = res["meta"]["choices"][f"drop_params_{h}"]
        ytr, yva = S["train"]["tg"][h]["drop"], S["val"]["tg"][h]["drop"]
        for g, cols in G.items():
            ix = [names.index(c) for c in cols]
            b = S1.lgb_fit(params, S["train"]["X"][:, ix], ytr, S["val"]["X"][:, ix], yva,
                           S1.SEEDS[0], "binary")
            for n in ("val", "test_etoile"):
                m = S[n]["drop_now"] == 0
                y = S[n]["tg"][h]["drop"][m]
                p = b.predict(S[n]["X"][m][:, ix], num_iteration=b.best_iteration)
                out["onset_pr_auc"].setdefault(n, {}).setdefault(g, {})[h] = \
                    float(average_precision_score(y, p))
                out["onset_prevalence"].setdefault(n, {})[h] = float(y.mean())
            S1.log(f"h={h} {g:14s} ({len(cols)} features): " + "  ".join(
                f"{n} {out['onset_pr_auc'][n][g][h]:.3f}" for n in ("val", "test_etoile")))
    json.dump(out, open(os.path.join(S1.OUT, "stage1_ablation.json"), "w"), indent=1)
    print("\n| features | n | " + " | ".join(f"{n} {h} ms" for n in ("val", "test_etoile")
                                             for h in D.HORIZONS_MS) + " |")
    print("|" + "---|" * (2 + 2 * len(D.HORIZONS_MS)))
    print("| (onset prevalence) | | " + " | ".join(
        f"{out['onset_prevalence'][n][h]:.3f}" for n in ("val", "test_etoile")
        for h in D.HORIZONS_MS) + " |")
    for g in G:
        print(f"| {g} | {len(G[g])} | " + " | ".join(
            f"{out['onset_pr_auc'][n][g][h]:.3f}" for n in ("val", "test_etoile")
            for h in D.HORIZONS_MS) + " |")


if __name__ == "__main__":
    main()
