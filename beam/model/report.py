#!/usr/bin/env python3
"""Markdown tables from experiments/results/phase1_4/stage1.json (onset metrics first).

  ~/venvs/ns3ml/bin/python beam/model/report.py [path/to/stage1.json] [--summary]
"""
import json
import os
import sys

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "results",
                       "phase1_4", "stage1.json")
SPLITS = ["val", "test_seen", "test_cars", "test_etoile"]
DROP_MODELS = ["persistence", "obs_persistence", "slope_rule", "lightgbm"]
BEAM_MODELS = ["persistence", "last_sweep", "lightgbm"]


def get(d, path):
    for k in path.split("."):
        if d is None or k not in d:
            return None
        d = d[k]
    return d


def fmt(v, nd=3, pct=False):
    if v is None:
        return "–"
    m, s = v["mean"], v["std"]
    if m != m:
        return "–"
    k = 100 if pct else 1
    out = f"{k * m:.{nd}f}"
    if s > 0:
        out += f" ± {k * s:.{nd}f}"
    return out


def tables(res):
    R = res["results"]
    hs = sorted(R["lightgbm"]["val"], key=int)
    a = ["| model | split | h ms | **onset prev** | **onset PR-AUC** | onset ROC-AUC | onset F1 | "
         "onset recall @5 % FPR | all prev | all PR-AUC | events warned % | false alarms /UE-min |",
         "|" + "---|" * 12]
    b = ["| model | split | h ms | beam top-1 % | beam top-3 % | SNR loss dB | "
         "serving-SNR MAE dB | best-SNR MAE dB |", "|" + "---|" * 8]
    for m in DROP_MODELS:
        for n in SPLITS:
            for h in hs:
                r = R[m][n][h]
                a.append("| " + " | ".join([
                    m, n, h, fmt(get(r, "blockage.onset.prevalence")),
                    "**" + fmt(get(r, "blockage.onset.pr_auc")) + "**",
                    fmt(get(r, "blockage.onset.roc_auc")), fmt(get(r, "blockage.onset.f1")),
                    fmt(get(r, "blockage.onset.recall_at_fpr")),
                    fmt(get(r, "blockage.all.prevalence")), fmt(get(r, "blockage.all.pr_auc")),
                    fmt(get(r, "events.event_recall"), 1, True),
                    fmt(get(r, "events.false_alarms_per_min"), 2)]) + " |")
    for m in BEAM_MODELS:
        for n in SPLITS:
            for h in hs:
                r = R[m][n][h]
                b.append("| " + " | ".join([
                    m, n, h, fmt(get(r, "beam.top1"), 1, True), fmt(get(r, "beam.top3"), 1, True),
                    fmt(get(r, "beam.snr_loss_db"), 2), fmt(get(r, "serving_snr_mae_db"), 2),
                    fmt(get(r, "best_snr_mae_db"), 2)]) + " |")
    return "\n".join(a), "\n".join(b)


def summary(res, nd_std=False):
    """One combined table: model x split x horizon, onset blockage first."""
    R = res["results"]
    hs = sorted(R["lightgbm"]["val"], key=int)
    rows = ["| model | split | h ms | onset prev | **onset PR-AUC** | all prev | all PR-AUC | "
            "events warned % | false alarms /UE-min | beam top-1 % | beam top-3 % | SNR loss dB |",
            "|" + "---|" * 12]
    f = (lambda v, nd=3, pct=False: fmt(v, nd, pct)) if nd_std else \
        (lambda v, nd=3, pct=False: fmt(v and {"mean": v["mean"], "std": 0}, nd, pct))
    for m, beam_m in (("persistence", "last_sweep"), ("slope_rule", None), ("lightgbm", "lightgbm")):
        for n in SPLITS:
            for h in hs:
                r, rb = R[m][n][h], (R[beam_m][n][h] if beam_m else {})
                name = "persistence / last sweep" if m == "persistence" else m
                rows.append("| " + " | ".join([
                    name, n, h, f(get(r, "blockage.onset.prevalence")),
                    "**" + f(get(r, "blockage.onset.pr_auc")) + "**",
                    f(get(r, "blockage.all.prevalence")), f(get(r, "blockage.all.pr_auc")),
                    f(get(r, "events.event_recall"), 1, True),
                    f(get(r, "events.false_alarms_per_min"), 2),
                    f(get(rb, "beam.top1"), 1, True), f(get(rb, "beam.top3"), 1, True),
                    f(get(rb, "beam.snr_loss_db"), 2)]) + " |")
    return "\n".join(rows)



if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    res = json.load(open(args[0] if args else DEFAULT))
    if "--summary" in sys.argv:
        print(summary(res))
        sys.exit()
    a, b = tables(res)
    print("### Blockage (SNR-drop at t+h; onset = not in a drop at t)\n")
    print(a)
    print("\n### Beam and SNR at t+h\n")
    print(b)
    print("\nchoices:", json.dumps(res["meta"]["choices"], default=str))
