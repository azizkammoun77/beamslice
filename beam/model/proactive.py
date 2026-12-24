#!/usr/bin/env python3
"""End-to-end proactive beam switching, simulated on the stride-1 evaluation splits
(the standard end-to-end metric for every stage-2 model, docs/phase1-model.md §7.11).

Per (run, UE), over the sample times t (10 ms steps), the beam in use b(t) gives the
served SNR = true (unquantized) SNR of b(t) at t.

- Reactive baseline: b(t) = the serving beam of the dataset, i.e. the best beam of the
  latest held SSB sweep (20 ms period): it switches only after a sweep has measured
  the change.
- Proactive: an alarm at t (drop score for horizon h >= the threshold fixed on val for
  1 or 5 false alarms per UE-minute, per seed) switches to the model's predicted best
  beam at t+h (top-1 of its re-ranking head; models without a beam head take the best
  beam of the held sweep other than the serving one), used from t+1 (one step of
  decision/switch latency) through t+h; a new alarm replaces it; otherwise reactive.
- Oracle bound: the true best beam at every step (no model can beat it by switching
  beams of this cell).

Outage: served SNR < R(t) - 10 dB, with R(t) the reference of the blockage label
(dataset.snr_drop_blockage on the best-beam SNR). A labelled blockage is an outage of
every beam by construction, so it cannot be avoided by switching beams; what switching
can avoid is outage of a stale beam while a better one is still above threshold.

Per split, model, horizon and FA budget:
- events: runs of reactive outage steps; avoided_pct: % with no proactive outage step
  inside the run (oracle: the same with the best beam);
- gain_blk_db: mean served SNR (proactive - reactive) over labelled blockage steps;
- gain_clear_db: the same outside blockages (< 0: cost of false alarms);
- saved_ms_per_min: outage time saved per UE-minute (proactive vs reactive);
- on_pred_pct: % of time on the predicted beam.
Also the val-fixed event recall and realized false alarms/UE-min (metrics.event_metrics).

test_etoile is reported as "seen during development"; test_etoile_final is never loaded.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/proactive.py --tags tcn_gen --lgb
  ~/venvs/ns3ml/bin/python beam/model/proactive.py --report [--name gen]
"""
import argparse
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
import metrics as M  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))
from dataset import snr_drop_blockage  # noqa: E402

OUT = runspec.OUT
FA_TARGETS = (1.0, 5.0)
DROP_DB = 10.0          # the blockage label's drop below its reference
LATENCY = 1             # steps between the alarm and the switch


def _runs(x):
    z = np.r_[0, x.astype(np.int8), 0]
    d = np.diff(z)
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def blocks(split):
    """Per (run, UE) block of the split's sample index: arrays on its sample times."""
    out = []
    for r, d in enumerate(split.runs):
        _, ref = snr_drop_blockage(d["best_snr"], D.DT_MS, drop_db=DROP_DB, return_ref=True)
        mr = np.flatnonzero(split.index[:, 0] == r)
        for u in np.unique(split.index[mr, 1]):
            rows = mr[split.index[mr, 1] == u]
            ts = split.index[rows, 2]
            assert np.all(np.diff(ts) == 1) and np.all(np.diff(rows) == 1), "needs stride 1"
            snr = d["beam_snr"][ts, u]                                   # [n, 64] true
            serv = d["serving_beam"][ts, u].astype(np.int64)
            sw = d["sweep_obs"][ts, u].astype(np.float32).copy()
            sw[np.arange(len(ts)), serv] = -np.inf
            out.append(dict(
                sl=slice(rows[0], rows[-1] + 1), snr=snr,
                thr=(ref[ts, u] - DROP_DB).astype(np.float32),         # NaN: no baseline
                lab=d["drop"][ts, u].astype(bool),
                react=np.take_along_axis(snr, serv[:, None], 1)[:, 0],
                best=snr.max(1), runner_up=sw.argmax(1)))
    return out


def policy_snr(b, alarm, beam, h):
    """Served SNR of the proactive policy on one block (alarm, beam: per sample time)."""
    n = len(alarm)
    i = np.where(alarm, np.arange(n), -1)
    last = np.maximum.accumulate(i)                     # latest alarm at or before t
    last = np.r_[np.full(LATENCY, -1), last[:n - LATENCY]]   # ... at or before t - LATENCY
    on = (last >= 0) & (np.arange(n) - last <= h)
    served = b["react"].copy()
    k = np.flatnonzero(on)
    served[k] = b["snr"][k, beam[last[k]]]
    return served, on


def outcome(B, served_fn):
    """Sums over the blocks of one split for one policy (served_fn(block) -> served, on)."""
    acc = dict(events=0, avoided=0, out_r=0, out_p=0, blk=0, gain_blk=0.0, clear=0,
               gain_clear=0.0, on=0, steps=0)
    for b in B:
        served, on = served_fn(b)
        ok = ~np.isnan(b["thr"])
        o_r = ok & (b["react"] < b["thr"])
        o_p = ok & (served < b["thr"])
        st, en = _runs(o_r)
        acc["events"] += len(st)
        acc["avoided"] += sum(not o_p[s:e].any() for s, e in zip(st, en))
        acc["out_r"] += int(o_r.sum())
        acc["out_p"] += int(o_p.sum())
        g = served - b["react"]
        acc["blk"] += int(b["lab"].sum())
        acc["gain_blk"] += float(g[b["lab"]].sum())
        acc["clear"] += int((~b["lab"]).sum())
        acc["gain_clear"] += float(g[~b["lab"]].sum())
        acc["on"] += int(on.sum())
        acc["steps"] += len(served)
    minutes = acc["steps"] * D.DT_MS / 60000.0
    return dict(events=acc["events"],
                avoided_pct=100.0 * acc["avoided"] / max(acc["events"], 1),
                gain_blk_db=acc["gain_blk"] / max(acc["blk"], 1),
                gain_clear_db=acc["gain_clear"] / max(acc["clear"], 1),
                saved_ms_per_min=(acc["out_r"] - acc["out_p"]) * D.DT_MS / minutes,
                reactive_outage_ms_per_min=acc["out_r"] * D.DT_MS / minutes,
                on_pred_pct=100.0 * acc["on"] / max(acc["steps"], 1),
                ue_minutes=minutes)


def oracle(B):
    return outcome(B, lambda b: (b["best"], np.ones(len(b["best"]), bool)))


def val_thresholds(S, P_seed, j, h, mode="exact"):
    import compare2 as C
    pts = C.event_curve(S["val"][0], h, P_seed["val"][0][:, j], mode)
    return {fa: C.thr_at(pts, fa) for fa in FA_TARGETS}


def evaluate(S, preds):
    """preds: {model: {seed: {split: (drop prob [N, 3], ranked beams [N, 3, k] or None)}}}.
    Returns {"oracle": {split: ...}, "models": {model: {split: {h: {fa: {metric: [seeds]}}}}}}."""
    B = {n: blocks(S[n][0]) for n in S["eval"]}
    res = dict(oracle={n: oracle(B[n]) for n in S["eval"]}, models={},
               fa_targets=list(FA_TARGETS), latency_steps=LATENCY)
    for name, by_seed in preds.items():
        R = res["models"][name] = {}
        for s, P in by_seed.items():
            for j, h in enumerate(D.HORIZONS_MS):
                k = D.h_steps(h)
                thr = val_thresholds(S, P, j, h)
                thr_w = val_thresholds(S, P, j, h, "window")
                for n in S["eval"]:
                    p, rk = P[n]
                    for fa in FA_TARGETS:
                        alarm = p[:, j] >= thr[fa]
                        e = M.event_metrics(S[n][0], k, alarm)

                        def fn(b, alarm=alarm, rk=rk, j=j, k=k):
                            a = alarm[b["sl"]]
                            beam = (rk[b["sl"], j, 0].astype(np.int64) if rk is not None
                                    else b["runner_up"])
                            return policy_snr(b, a, beam, k)
                        o = outcome(B[n], fn)
                        o.update(recall=e["event_recall"], fa_per_min=e["false_alarms_per_min"])
                        ew = M.event_metrics(S[n][0], k, p[:, j] >= thr_w[fa], mode="window")
                        o.update(recall_window=ew["event_recall"],
                                 fa_per_min_window=ew["false_alarms_per_min"])
                        cell = R.setdefault(n, {}).setdefault(str(h), {}).setdefault(f"{fa:g}", {})
                        for key, v in o.items():
                            cell.setdefault(key, []).append(float(v))
            print(f"  proactive: {name} seed {s} done", flush=True)
    return res


# --------------------------------------------------------------------------- #
def _f(v, d=1, pm=True):
    v = [x for x in v if x == x]
    if not v:
        return "-"
    m = np.mean(v)
    return f"{m:.{d}f} ± {np.std(v):.{d}f}" if pm and len(v) > 1 else f"{m:.{d}f}"


def split_label(n):
    return f"{n} (dev)" if n == "test_etoile" else n


def report(name):
    res = json.load(open(os.path.join(OUT, f"proactive_{name}.json")))
    models = list(res["models"])
    splits = list(res["oracle"])
    print("Event recall (%) at thresholds fixed on val; realized false alarms/UE-min\n")
    hdr = " | ".join(f"{m} @{fa} recall | FA/min" for fa in ("1", "5") for m in models)
    print(f"| split | h ms | {hdr} |")
    print("|---|---|" + "---|---|" * 2 * len(models))
    for n in splits:
        for h in ("100", "200", "300"):
            cells = []
            for fa in ("1", "5"):
                for m in models:
                    c = res["models"][m][n][h][fa]
                    cells += [_f([100 * x for x in c["recall"]], 0), _f(c["fa_per_min"], 1)]
            print(f"| {split_label(n)} | {h} | " + " | ".join(cells) + " |")
    for fa in ("1", "5"):
        print(f"\nProactive switching, thresholds fixed on val for {fa} FA/UE-min "
              "(oracle: true best beam at every step)\n")
        print("| split | reactive outage ms/UE-min | model | h ms | outage events avoided % "
              "(oracle) | SNR gain in blockage dB (oracle) | SNR change outside dB | "
              "outage saved ms/UE-min (oracle) | time on predicted beam % |")
        print("|---|---|---|---|---|---|---|---|---|")
        for n in splits:
            O = res["oracle"][n]
            for m in models:
                for h in ("100", "200", "300"):
                    c = res["models"][m][n][h][fa]
                    print(f"| {split_label(n)} | {O['reactive_outage_ms_per_min']:.0f} | {m} | "
                          f"{h} | {_f(c['avoided_pct'], 1)} ({O['avoided_pct']:.1f}) | "
                          f"{_f(c['gain_blk_db'], 3)} ({O['gain_blk_db']:.2f}) | "
                          f"{_f(c['gain_clear_db'], 3)} | "
                          f"{_f(c['saved_ms_per_min'], 1)} ({O['saved_ms_per_min']:.0f}) | "
                          f"{_f(c['on_pred_pct'], 1)} |")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--lgb", action="store_true", help="also the LightGBM reference (all features)")
    ap.add_argument("--name", default="gen")
    ap.add_argument("--report", action="store_true", help="only print the tables")
    a = ap.parse_args(argv)
    if a.report:
        report(a.name)
        return
    import compare2 as C
    cached = all(os.path.exists(os.path.join(OUT, "preds", f"stage2_{t}_seed{s}.npz"))
                 for t in a.tags for s in a.seeds) and (not a.lgb or os.path.exists(
                     os.path.join(OUT, "preds", f"lgb_reference{runspec.train_suffix()}_seed0.npz")))
    if cached:     # evaluation splits only (no training bank, no model inputs)
        ev = D.available(D.SELECT_SPLITS) + D.available(D.DEV_TEST_SPLITS)
        S = dict(select=D.available(D.SELECT_SPLITS), eval=ev)
        for n in ev:
            S[n] = (D.load_split(n), None)
    else:
        import stage2 as S2
        S = S2.load_all(False, False)
    assert runspec.FINAL_SPLIT not in S["eval"]
    preds = {}
    for t in a.tags:
        cfg = C.seed_files(t, a.seeds)[a.seeds[0]]["config"]
        preds[t] = C.predictions(t, a.seeds, S, cfg)
    if a.lgb:
        cfg = C.seed_files(a.tags[0], a.seeds)[a.seeds[0]]["config"] if a.tags else None
        train = cfg["train_splits"] if cfg else runspec.train_splits()
        preds["lgb_all"] = {0: C.lgb_predictions(S, train)["all"]}
    res = evaluate(S, preds)
    path = os.path.join(OUT, f"proactive_{a.name}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(f"wrote {path}")
    report(a.name)


if __name__ == "__main__":
    main()
