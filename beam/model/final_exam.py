#!/usr/bin/env python3
"""Phase-1 final exam (docs/phase1-model.md §7.27). Two commands:

  freeze  -- from val only: the frozen model's val-fixed alarm thresholds (exact event
             metric, 1 and 5 FA/UE-min), the conformal quantiles (alpha 0.1, marginal and
             Mondrian) and the observed-label bias ratios for per-site calibration ->
             beam/model/final_frozen.json (committed; the exam reads only this file + the
             trained models).
  exam    -- the frozen model on ONE split: onset normalized AP (exact target, the corrected
             rule's metric) and the window metric per horizon, event recall / realized FA at
             the frozen thresholds, per-site calibrated thresholds (first 60 s of one run,
             observed drops, bias-corrected; every run takes a turn), conformal coverage.
             Default --split test_etoile (dev, for a dry run). test_etoile_final needs
             --approved and is loaded only then (data.load_split(..., final=True)).

The frozen model: per seed s in 0-2, p = 0.6 * LightGBM-window(s) + 0.4 * hybrid TCN(s)
(tcn --hand abs --target window --tol 2); the reported numbers are mean ± std over the seeds.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py freeze
  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py exam            # dry run
  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py exam \\
      --split test_etoile_final --approved                                         # the exam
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
import metrics as M  # noqa: E402

OUT = runspec.OUT
FROZEN = os.path.join(os.path.dirname(__file__), "final_frozen.json")
MODEL = dict(lgb="window", net="tcn_win2_handabs_gen_geo", weights=[0.6, 0.4], seeds=[0, 1, 2])
FA = (1.0, 5.0)
CALIB_S = 60


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def val_ensemble():
    import ensemble as E
    P = E.load_preds(["val"], MODEL["seeds"], [MODEL["net"]], MODEL["lgb"])
    members = [list(P)[0], MODEL["net"]]
    return {s: E.combine(P, members, MODEL["weights"], s, ["val"])["val"] for s in MODEL["seeds"]}


def freeze():
    import calibrate as Cal
    import compare2 as C
    import conformal_ens as CE
    sp = D.load_split("val")
    pv = val_ensemble()
    vo = Cal.View(sp, list(range(len(sp.runs))), observed=True)
    dn = sp.drop_now() == 0
    fr = dict(model=MODEL, fa_budgets=list(FA), calib_s=CALIB_S, alpha=CE.ALPHA,
              made=time.strftime("%Y-%m-%d %H:%M"), seeds={})
    for s in MODEL["seeds"]:
        cell = {}
        for j, h in enumerate(D.HORIZONS_MS):
            pts = C.event_curve(sp, h, pv[s][:, j])
            thr = {f"{fa:g}": C.thr_at(pts, fa) for fa in FA}
            ratio = {}
            for fa in FA:
                a = pv[s][:, j] >= thr[f"{fa:g}"]
                ft = M.event_metrics(sp, D.h_steps(h), a)["false_alarms_per_min"]
                fo = M.event_metrics(vo, D.h_steps(h), a)["false_alarms_per_min"]
                ratio[f"{fa:g}"] = max(ft, 1e-3) / max(fo, 1e-3)
            y, p = sp.onset_within(h)[dn], pv[s][dn, j]
            q = dict(marginal=CE.cq(np.where(y == 1, 1 - p, p)),
                     q0=CE.cq(p[y == 0]), q1=CE.cq(1 - p[y == 1]))
            cell[str(h)] = dict(thresholds=thr, bias_ratio=ratio, conformal=q)
        fr["seeds"][str(s)] = cell
        log(f"seed {s} frozen")
    json.dump(fr, open(FROZEN, "w"), indent=1)
    log(f"wrote {FROZEN}")


def predict_split(sp):
    """Ensemble probabilities [N, 3] per seed on a split (CPU)."""
    import lightgbm as lgb
    import features as F
    import seq as Q
    import stage2 as S2
    X, _ = F.split_features(sp)
    X = X.astype(np.float32)
    bank = Q.Bank([sp])
    out = {}
    w = MODEL["weights"]
    for s in MODEL["seeds"]:
        pl = np.stack([lgb.Booster(model_file=os.path.join(
            OUT, "models", f"lgb_{MODEL['lgb']}{runspec.train_suffix()}_seed{s}_h{h}.txt")).predict(X)
            for h in D.HORIZONS_MS], 1)
        cfg = json.load(open(os.path.join(OUT, "models", f"stage2_{MODEL['net']}_seed{s}.config.json")))
        net = S2.net_from_config(cfg)
        import torch
        net.load_state_dict(torch.load(os.path.join(OUT, "models", f"stage2_{MODEL['net']}_seed{s}.pt"),
                                       map_location="cpu"))
        pn, _, _, _ = S2.predict(net, sp, bank, cfg["absolute"])
        out[s] = w[0] * pl + w[1] * pn
        log(f"seed {s} predicted")
    return out


def exam(split, approved):
    import calibrate as Cal
    import conformal_ens as CE
    import stage2 as S2
    if split == runspec.FINAL_SPLIT:
        assert approved, "test_etoile_final is the one-shot final exam: pass --approved"
        sp = D.load_split(split, final=True)
    else:
        assert split not in runspec.TRAIN_SPLITS
        sp = D.load_split(split)
    fr = json.load(open(FROZEN))
    assert fr["model"] == MODEL, "final_frozen.json does not match the frozen model"
    P = predict_split(sp)
    dn = sp.drop_now() == 0
    res = dict(split=split, model=MODEL, frozen=fr["made"], per_seed={})
    for s in MODEL["seeds"]:
        r = {}
        for j, h in enumerate(D.HORIZONS_MS):
            k = D.h_steps(h)
            p = P[s][:, j]
            fz = fr["seeds"][str(s)][str(h)]
            c = dict(norm_ap=S2.norm_ap(sp.targets(h)["drop"][dn], p[dn]),
                     window_norm_ap=S2.norm_ap(sp.onset_within(h)[dn], p[dn]))
            for fa in FA:
                e = M.event_metrics(sp, k, p >= fz["thresholds"][f"{fa:g}"])
                c[f"val_fixed@{fa:g}"] = (e["event_recall"], e["false_alarms_per_min"])
                site = []
                for cr in range(len(sp.runs)):
                    test = [x for x in range(len(sp.runs)) if x != cr]
                    tv = Cal.View(sp, test)
                    cv = Cal.View(sp, [cr], t_max=D.WINDOW - 1 + int(CALIB_S * 1000 / D.DT_MS),
                                  observed=True)
                    tc = Cal.thr_for(cv, p[cv.rows], k, fa / fz["bias_ratio"][f"{fa:g}"])
                    e = M.event_metrics(tv, k, p[tv.rows] >= tc)
                    site.append((e["event_recall"], e["false_alarms_per_min"]))
                c[f"site@{fa:g}"] = tuple(float(np.mean(x)) for x in zip(*site))
            y, pp = sp.onset_within(h)[dn], p[dn]
            q = fz["conformal"]
            c["conformal_marginal"] = CE.stats(*CE.sets_from(pp, q["marginal"], q["marginal"]), y)
            c["conformal_mondrian"] = CE.stats(*CE.sets_from(pp, q["q0"], q["q1"]), y)
            r[str(h)] = c
        res["per_seed"][str(s)] = r
    path = os.path.join(OUT, f"final_exam_{split}.json")
    json.dump(res, open(path, "w"), indent=1, default=float)
    log(f"wrote {path}")
    report(res)


def report(res):
    S = list(res["per_seed"].values())
    H = ("100", "200", "300")
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"  # noqa: E731
    print(f"\nFinal exam on {res['split']} (frozen {res['frozen']}), mean ± std over seeds\n")
    print("| h ms | onset norm AP | window norm AP | val-fixed @1 recall / FA | @5 | site-calibrated @1 | @5 | "
          "Mondrian coverage drops / no-drops |")
    print("|---|---|---|---|---|---|---|---|")
    for h in H:
        g = lambda k, i: np.mean([x[h][k][i] for x in S])  # noqa: E731
        cm = [x[h]["conformal_mondrian"] for x in S]
        print(f"| {h} | {ms([x[h]['norm_ap'] for x in S])} | {ms([x[h]['window_norm_ap'] for x in S])} | "
              + " | ".join(f"{100 * g(k, 0):.0f} % / {g(k, 1):.1f}" for k in ("val_fixed@1", "val_fixed@5", "site@1", "site@5"))
              + f" | {100 * np.mean([c['coverage_drop'] for c in cm]):.0f} % / "
              f"{100 * np.mean([c['coverage_nodrop'] for c in cm]):.0f} % |")
    g = [runspec.combine({"x": np.mean([x[h]["norm_ap"] for h in H])}) for x in S]
    print(f"\nmean onset norm AP over horizons: {np.mean(g):.4f} ± {np.std(g):.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "exam"])
    ap.add_argument("--split", default="test_etoile")
    ap.add_argument("--approved", action="store_true",
                    help="required for test_etoile_final (the one-shot final exam)")
    a = ap.parse_args(argv)
    freeze() if a.cmd == "freeze" else exam(a.split, a.approved)


if __name__ == "__main__":
    main()
