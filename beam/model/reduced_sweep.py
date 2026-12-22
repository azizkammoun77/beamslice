#!/usr/bin/env python3
"""Reduced sweep: beam choice when the full SSB sweep runs every 40 / 80 / 160 ms instead
of 20 ms (measurement overhead, the goal of 3GPP BM-Case2), docs/phase1-model.md §7.12.

Per sweep period P, the measurements are rebuilt from the raw per-beam SNR with that
period (data.process_run(sweep_ms=P), seq.SWEEP_MS = P): held sweep, serving beam, serving
SNR, observable drop state. The serving-beam SNR is still monitored every 10 ms step.
Policies, at every sample time t (10 ms steps):

- reactive@P: the best beam of the latest sweep (held between sweeps);
- model@P: the model's predicted best beam, top-1 of its re-ranking head for the shortest
  horizon (100 ms), from its inputs at period P. The stage-2 models were trained with
  20 ms sweeps (plus 20 % dropped sweeps) and have no "best beam now" head: this is a
  zero-shot estimate, a lower bound for a predictor trained for reduced sweeps;
- oracle: the true best beam (no overhead bound).

Metrics per split, policy and P: top-1 (beam = true best beam at t), mean and p95 SNR
loss vs the oracle (dB), outage (served SNR < R(t) - 10 dB, R the blockage label's
reference) in ms per UE-minute; sweep overhead saved vs 20 ms = 1 - 20/P.

test_etoile is reported as "seen during development"; test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/reduced_sweep.py --tags tcn_gen
  ~/venvs/ns3ml/bin/python beam/model/reduced_sweep.py --report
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from dataset import snr_drop_blockage  # noqa: E402

OUT = runspec.OUT
PERIODS = (20, 40, 80, 160)
DROP_DB = 10.0
H_INDEX = 0              # the 100 ms head


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def at_period(sp, P):
    """The split with its measurements rebuilt for sweep period P (ground truth unchanged)."""
    runs = []
    for d in sp.runs:
        e = D.process_run(d["beam_snr"], D.DT_MS, float(P))
        e["run"] = d["run"]
        runs.append(e)
    return D.Split(sp.name, runs, sp.stride)


def model_beams(tag, seed, spP, P, cfg):
    """Top-1 predicted beam per sample at period P (cached). Re-inference at 20 ms
    reproduces the compare2.py cache exactly (checked on val, 2026-12-22)."""
    path = os.path.join(OUT, "preds", f"reduced_{tag}_P{P}_seed{seed}_{spP.name}.npz")
    if os.path.exists(path):
        return np.load(path)["beam"]
    if P == D.SWEEP_MS:      # the cached 20 ms predictions of compare2.py
        z = os.path.join(OUT, "preds", f"stage2_{tag}_seed{seed}.npz")
        if os.path.exists(z):
            return np.load(z)[f"{spP.name}_rk"][:, H_INDEX, 0].astype(np.int16)
    import torch
    import seq as Q
    import stage2 as S2
    Q.SWEEP_MS = float(P)
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if cfg["absolute"] else 0)
    net = S2.Net(cfg["model"], f_in, cfg.get("n_ue"))
    net.load_state_dict(torch.load(os.path.join(OUT, "models", f"stage2_{tag}_seed{seed}.pt"),
                                   map_location="cpu"))
    net.to(S2.DEVICE)
    bank = Q.Bank([spP]).to(S2.DEVICE)
    _, rk, _, _ = S2.predict(net, spP, bank, cfg["absolute"])
    beam = rk[:, H_INDEX, 0].astype(np.int16)
    np.savez_compressed(path, beam=beam)
    return beam


def score(spP, beam):
    """Metrics of a per-sample beam choice on a split (sample index order)."""
    n, top1, loss, out_steps, losses = 0, 0, 0.0, 0, []
    for r, d in enumerate(spP.runs):
        _, ref = snr_drop_blockage(d["best_snr"], D.DT_MS, drop_db=DROP_DB, return_ref=True)
        m = spP.index[:, 0] == r
        u, t = spP.index[m, 1], spP.index[m, 2]
        b = beam[m].astype(np.int64)
        served = d["beam_snr"][t, u, b]
        best = d["best_snr"][t, u]
        thr = ref[t, u] - DROP_DB
        lo = best - served
        n += len(b)
        top1 += int((b == d["best_beam"][t, u]).sum())
        loss += float(lo.sum())
        losses.append(lo)
        out_steps += int(np.sum(~np.isnan(thr) & (served < thr)))
    minutes = n * D.DT_MS / 60000.0
    return dict(top1=top1 / n, loss_db=loss / n,
                loss_p95_db=float(np.percentile(np.concatenate(losses), 95)),
                outage_ms_per_min=out_steps * D.DT_MS / minutes, ue_minutes=minutes)


def run(tags, seeds, periods):
    import compare2 as C
    splits = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
    assert runspec.FINAL_SPLIT not in splits
    res = dict(periods=list(periods), seeds=seeds, splits=splits, h_ms=D.HORIZONS_MS[H_INDEX],
               overhead_saved_pct={str(P): 100.0 * (1 - 20.0 / P) for P in periods},
               results={})
    for n in splits:
        sp = D.load_split(n)
        R = res["results"][n] = {}
        for P in periods:
            spP = sp if P == D.SWEEP_MS else at_period(sp, P)
            cell = R[str(P)] = {}
            cell["reactive"] = score(spP, spP.gather("serving_beam"))
            cell["oracle"] = score(spP, spP.gather("best_beam"))
            for tag in tags:
                cfg = C.seed_files(tag, seeds)[seeds[0]]["config"]
                per = []
                for s in seeds:
                    b = model_beams(tag, s, spP, P, cfg)
                    per.append(score(spP, b))
                cell[tag] = {k: [p[k] for p in per] for k in per[0]}
            log(f"{n} P={P}: reactive top1 {cell['reactive']['top1']:.3f} loss "
                f"{cell['reactive']['loss_db']:.2f} dB | "
                + " | ".join(f"{t} top1 {np.mean(cell[t]['top1']):.3f} loss "
                             f"{np.mean(cell[t]['loss_db']):.2f} dB" for t in tags))
        del sp
    return res


def _f(v, d):
    v = v if isinstance(v, list) else [v]
    return f"{np.mean(v):.{d}f}" + (f" ± {np.std(v):.{d}f}" if len(v) > 1 else "")


def report(name):
    res = json.load(open(os.path.join(OUT, f"reduced_sweep_{name}.json")))
    print("| split | sweep ms (overhead saved) | policy | top-1 % | SNR loss dB | p95 loss dB | "
          "outage ms/UE-min |")
    print("|---|---|---|---|---|---|---|")
    for n, R in res["results"].items():
        for P, cell in R.items():
            for pol, c in cell.items():
                if pol == "oracle" and P != str(res["periods"][0]):
                    continue
                lab = f"{n} (dev)" if n == "test_etoile" else n
                per = "any" if pol == "oracle" else f"{P} ({res['overhead_saved_pct'][P]:.0f} %)"
                print(f"| {lab} | {per} | {pol} | {_f([100 * x for x in np.atleast_1d(c['top1'])], 1)} | "
                      f"{_f(c['loss_db'], 2)} | {_f(c['loss_p95_db'], 2)} | "
                      f"{_f(c['outage_ms_per_min'], 0)} |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=["tcn_gen"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--periods", type=int, nargs="+", default=list(PERIODS))
    ap.add_argument("--name", default="gen")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if not a.report:
        res = run(a.tags, a.seeds, a.periods)
        path = os.path.join(OUT, f"reduced_sweep_{a.name}.json")
        json.dump(res, open(path, "w"), indent=1)
        log(f"wrote {path}")
    report(a.name)


if __name__ == "__main__":
    main()
