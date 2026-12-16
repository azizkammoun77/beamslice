#!/usr/bin/env python3
"""Stage-2 summary tables from experiments/results/phase1_4/stage2_*.json.

  ~/venvs/ns3ml/bin/python beam/model/report2.py [tag ...]   (default: every stage-2 run)

Table 1: selection score (mean onset normalized AP over the selection splits and
horizons; the stage-2 rule) per model, with the LightGBM references.
Table 2: per model x split x horizon: onset PR-AUC (prevalence), event recall, false
alarms/UE-min (val max-F1 threshold), beam top-1, serving-SNR MAE. Mean (± std over
seeds). test_etoile is labelled "seen in dev".
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import data as D  # noqa: E402
from stage1 import OUT  # noqa: E402

LABEL = {"test_etoile": "test_etoile (seen in dev)"}


def load(tags):
    runs = {}
    for f in sorted(glob.glob(os.path.join(OUT, "stage2_*.json"))):
        name = os.path.basename(f)[len("stage2_"):-5]
        if name.endswith("_quick") or name.startswith(("conformal_", "adapt_")):
            continue
        if tags and name not in tags:
            continue
        d = json.load(open(f))
        if name.startswith("lgb_reference"):
            for k, R in d["results"].items():
                runs[f"{k} ({name})"] = dict(results=R, select=D.available(D.SELECT_SPLITS),
                                             seeds=3)
        else:
            runs[name] = dict(results=d["results"][name], select=d["meta"]["select_splits"],
                              seeds=len(d["meta"]["seeds"]))
    return runs


def v(r, *keys):
    for k in keys:
        r = r[k] if k in r else r[str(k)]
    return r


def fmt(x, nd=3, pct=False, std=True):
    m, s = x["mean"], x["std"]
    if pct:
        m, s = 100 * m, 100 * s
        nd = 1
    return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if std and s > 0 else "")


def main():
    runs = load(set(sys.argv[1:]))
    print("| model | seeds | selection score | " + " | ".join(
        f"{n} norm AP {h}" for n in D.available(D.SELECT_SPLITS) for h in D.HORIZONS_MS) + " |")
    print("|---|---|---|" + "---|" * (len(D.available(D.SELECT_SPLITS)) * 3))
    for name, r in runs.items():
        R, sel = r["results"], [n for n in r["select"] if n in r["results"]]
        cells = [v(R, n, h, "blockage", "onset", "norm_ap") for n in sel for h in D.HORIZONS_MS]
        score = np.mean([c["mean"] for c in cells])
        print(f"| {name} | {r['seeds']} | **{score:.3f}** | " +
              " | ".join(fmt(c, std=False) for c in cells) + " |")
    print("\n| model | split | h | onset PR-AUC (prev) | event recall | FA/min | beam top-1 % | "
          "serving MAE dB |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in runs.items():
        for n, byh in r["results"].items():
            for h in D.HORIZONS_MS:
                m = byh[str(h)] if str(h) in byh else byh[h]
                on = m["blockage"]["onset"]
                beam = fmt(m["beam"]["top1"], pct=True) if "beam" in m else "–"
                mae = fmt(m["serving_snr_mae_db"], 2) if "serving_snr_mae_db" in m else "–"
                print(f"| {name} | {LABEL.get(n, n)} | {h} | {fmt(on['pr_auc'])} "
                      f"({on['prevalence']['mean']:.3f}) | {fmt(m['events']['event_recall'], pct=True)} | "
                      f"{fmt(m['events']['false_alarms_per_min'], 1)} | {beam} | {mae} |")


if __name__ == "__main__":
    main()
