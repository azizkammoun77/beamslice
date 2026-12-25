#!/usr/bin/env python3
"""Ensembles of cached predictions, no training (docs/phase1-model.md §7.16).

Members: LightGBM-all (seed-0 refit, compare2.lgb_predictions cache) and the stage-2 nets
(cached CPU predictions, per seed). For each net seed s, the ensemble combines that seed of
every net with LightGBM:
- prob: weighted mean of the drop probabilities;
- rank: weighted mean of val-CDF ranks (each member's score mapped through its empirical
  CDF on val, per horizon: the same fixed transform on every split, deployable).
  Deployability (checked 2026-12-24): the lookup table is built from the members' val
  scores only (no labels, nothing from the evaluated split) and stored with the model; with
  the table from val_gen or val_shift instead, LGB-all + TCN-window scores 0.1624 / 0.1599
  (val table 0.1627), and the plain probability average 0.1602.
Weights: grid on the simplex (step 0.1), chosen by the corrected selection score
(geometric mean over val / val_gen / val_shift of the onset normalized AP, mean over
horizons), averaged over seeds. The reported selection-split scores are therefore
in-sample for one or two weights; test_etoile (dev) is not used for the choice.
test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/ensemble.py
  ~/venvs/ns3ml/bin/python beam/model/ensemble.py --report
"""
import argparse
import itertools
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
SEL = runspec.SELECT_SPLITS
NETS = ("tcn_gen_geo", "tcn_abs_gen_geo")
STEP = 0.1


def norm_ap(y, p):
    from sklearn.metrics import average_precision_score
    prev = y.mean()
    return float("nan") if prev in (0, 1) else (average_precision_score(y, p) - prev) / (1 - prev)


def load_preds(splits, seeds, nets, lgb="reference", suffix=None):
    """lgb: "reference" = the exact-target seed-0 refit, shared by all seeds (key lgb_all);
    "window" / "exact" = lgb_variants.py, LightGBM seed s paired with net seed s (key
    lgb_window / lgb_exact). suffix: training-data suffix of the LightGBM files (default:
    runspec's default training data, _gen; _gen40 with train_gen2)."""
    suffix = runspec.train_suffix() if suffix is None else suffix
    P = {}
    if lgb == "reference":
        z = np.load(os.path.join(OUT, "preds", f"lgb_reference{runspec.train_suffix()}_seed0.npz"))
        P["lgb_all"] = {s: {n: z[f"all_{n}"] for n in splits} for s in seeds}   # one refit, shared
    else:
        P[f"lgb_{lgb}"] = {}
        for s in seeds:
            z = np.load(os.path.join(OUT, "preds", f"lgb_{lgb}{suffix}_seed{s}.npz"))
            P[f"lgb_{lgb}"][s] = {n: z[n] for n in splits}
    for t in nets:
        P[t] = {}
        for s in seeds:
            z = np.load(os.path.join(OUT, "preds", f"stage2_{t}_seed{s}.npz"))
            P[t][s] = {n: z[f"{n}_p"] for n in splits}
    return P


def val_cdf(P):
    """Each member's score -> its empirical CDF on val (per seed and horizon)."""
    R = {}
    for m, by_seed in P.items():
        R[m] = {}
        for s, by_split in by_seed.items():
            ref = np.sort(by_split["val"], axis=0)
            R[m][s] = {n: np.stack([np.searchsorted(ref[:, j], x[:, j], side="right") / len(ref)
                                    for j in range(x.shape[1])], 1)
                       for n, x in by_split.items()}
    return R


def simplex(k, step=STEP):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k):
        if sum(c) == n:
            yield tuple(x / n for x in c)


def scores(T, p):
    """{split: onset norm AP mean over horizons} for predictions p {split: [N, 3]}."""
    out = {}
    for n, (y, dn) in T.items():
        out[n] = float(np.mean([norm_ap(y[j][dn], p[n][dn, j]) for j in range(p[n].shape[1])]))
    return out


def combine(src, members, w, s, splits):
    return {n: sum(wi * src[m][s][n] for wi, m in zip(w, members)) for n in splits}


def run(seeds, nets, events=True, lgb="reference"):
    splits = D.available(SEL) + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in splits
    S = {n: D.load_split(n) for n in splits}
    T = {}
    for n, sp in S.items():
        dn = sp.drop_now() == 0
        T[n] = ([sp.targets(h)["drop"] for h in D.HORIZONS_MS], dn)
    P = load_preds(splits, seeds, nets, lgb)
    L = list(P)[0]                    # the LightGBM member's key
    src = {"prob": P, "rank": val_cdf(P)}
    T_sel = {n: T[n] for n in SEL}
    res = dict(seeds=seeds, step=STEP, members={}, configs={})
    # single models
    for m in [L, *nets]:
        sd = [0] if m == "lgb_all" else seeds
        per = [scores(T, {n: P[m][s][n] for n in splits}) for s in sd]
        res["members"][m] = dict(per_split={n: [x[n] for x in per] for n in splits},
                                 geo=[runspec.combine({n: x[n] for n in SEL}) for x in per])
    combos = [(L, nets[0])] + ([(L, nets[0], nets[1])] if len(nets) > 1 else [])
    for members in combos:
        for method in ("prob", "rank"):
            best = None
            for w in simplex(len(members)):
                if min(w) == 0:            # every member present (the singles are above)
                    continue
                g = [runspec.combine(scores(T_sel, combine(src[method], members, w, s, SEL)))
                     for s in seeds]
                if best is None or np.mean(g) > best[1]:
                    best = (w, float(np.mean(g)))
            w = best[0]
            per = [scores(T, combine(src[method], members, w, s, splits)) for s in seeds]
            name = "+".join(members) + f" ({method})"
            res["configs"][name] = dict(members=list(members), method=method, weights=list(w),
                                        per_split={n: [x[n] for x in per] for n in splits},
                                        geo=[runspec.combine({n: x[n] for n in SEL}) for x in per])
            print(f"{name}: w={w} geo {np.mean(res['configs'][name]['geo']):.4f}", flush=True)
    if events:
        import proactive
        Sx = dict(select=D.available(SEL), eval=splits, **{n: (S[n], None) for n in splits})
        preds = {m: {s: {n: (P[m][s][n], None) for n in splits} for s in ([0] if m == "lgb_all" else seeds)}
                 for m in [L, *nets]}
        for name, c in res["configs"].items():
            preds[name] = {s: {n: (combine(src[c["method"]], c["members"], c["weights"], s, [n])[n], None)
                               for n in splits} for s in seeds}
        ev = proactive.evaluate(Sx, preds)
        res["events"] = {m: {n: {h: {fa: dict(recall=c["recall"], fa_per_min=c["fa_per_min"])
                                     for fa, c in hv.items()} for h, hv in nv.items()}
                             for n, nv in mv.items()} for m, mv in ev["models"].items()}
    return res


def report(path):
    res = json.load(open(path))
    rows = {**res["members"], **res["configs"]}
    f = lambda v: f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else "")  # noqa: E731
    print("| model | weights | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |")
    print("|---|---|---|---|---|---|---|")
    for m, r in rows.items():
        w = "/".join(f"{x:.1f}" for x in r.get("weights", [])) or "-"
        ps = r["per_split"]
        print(f"| {m} | {w} | {f(ps['val'])} | {f(ps['val_gen'])} | {f(ps['val_shift'])} | "
              f"**{np.mean(r['geo']):.4f}" + (f" ± {np.std(r['geo']):.4f}" if len(r['geo']) > 1 else "")
              + f"** | {f(ps['test_etoile'])} |")
    if "events" in res:
        print("\nEvent recall % at val-fixed thresholds, h = 100 / 200 / 300 ms (realized FA/UE-min)\n")
        print("| model | split | @1 FA/min | FA/min | @5 FA/min | FA/min |\n|---|---|---|---|---|---|")
        for m, mv in res["events"].items():
            for n in mv:
                c = [" / ".join(f"{100 * np.mean(mv[n][h][fa]['recall']):.0f}" if k == 0 else
                                f"{np.mean(mv[n][h][fa]['fa_per_min']):.1f}" for h in ("100", "200", "300"))
                     for fa in ("1", "5") for k in (0, 1)]
                print(f"| {m} | {n} | " + " | ".join(c) + " |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--nets", nargs="+", default=list(NETS))
    ap.add_argument("--no-events", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--name", default="geo", help="output: OUT/ensemble_<name>.json")
    ap.add_argument("--lgb", default="reference", choices=["reference", "window", "exact"])
    a = ap.parse_args(argv)
    path = os.path.join(OUT, f"ensemble_{a.name}.json")
    if not a.report:
        res = run(a.seeds, a.nets, not a.no_events, a.lgb)
        json.dump(res, open(path, "w"), indent=1)
        print(f"wrote {path}")
    report(path)


if __name__ == "__main__":
    main()
