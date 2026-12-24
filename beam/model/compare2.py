#!/usr/bin/env python3
"""Phase 1.4 stage-2 model comparison (descriptive: the choice itself is the selection
score, docs/phase1-model.md §5; test_etoile is reported, never used to choose;
test_etoile_final is never loaded).

- Re-runs inference of every per-seed checkpoint on the CPU (cached in OUT/preds/) and
  checks it against the per-seed result files (onset normalized AP, Kaggle GPU runs).
- Per split and horizon, mean ± std over seeds: onset prevalence, PR-AUC, normalized AP,
  event recall at <= 1 and <= 5 false alarms per UE-minute (threshold swept on that
  split: the descriptive curve) and at the thresholds fixed on val for 1 / 5 FA/min
  (what a deployment would see: recall and realized FA/min), beam top-1/3, SNR MAE.
- Selection score per seed; pairwise model differences vs the seed spread.
- CPU inference latency (one UE, and per sample at 8 / 64 UEs), 1 and THREADS threads.
- Learning curves (selection score, train loss, per split) from the per-seed histories.
- End-to-end proactive beam switching (proactive.py) and the reduced-sweep beam choice
  (reduced_sweep.py, 20/40/80/160 ms sweeps) for every model compared.
- --lgb: LightGBM refit (seed 0, all features and relative-only, the stage-1 params) on
  the same training splits, for the recall-vs-false-alarm rows.

  BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/compare2.py \\
      --tags tcn_gen gru_gen cnngru_gen [--lgb] [--name gen]
  ~/venvs/ns3ml/bin/python beam/model/compare2.py --tags ... --name gen --report
  ~/venvs/ns3ml/bin/python beam/model/compare2.py --tags tcn_gen gru_gen cnngru_gen tcn_canyon --rules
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
FIG = os.path.join(os.path.dirname(__file__), "..", "figures",
                   "phase1_4_stage2_learning_curves.png")
FA_TARGETS = (1.0, 5.0)
N_THR = 40
COLORS = {"tcn": "#0072B2", "gru": "#E69F00", "cnngru": "#009E73"}   # Okabe-Ito (CVD-safe)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_files(tag, seeds):
    return {s: json.load(open(os.path.join(OUT, "seeds", f"stage2_{tag}_seed{s}.json")))
            for s in seeds}


def onset_nap(y, p):
    prev = y.mean()
    return (M.average_precision_score(y, p) - prev) / (1 - prev)


# --------------------------------------------------------------------------- #
# predictions (CPU, cached)
# --------------------------------------------------------------------------- #
def predictions(tag, seeds, S, cfg):
    import torch
    import seq as Q
    import stage2 as S2
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    out = {}
    for s in seeds:
        path = os.path.join(OUT, "preds", f"stage2_{tag}_seed{s}.npz")
        if os.path.exists(path):
            z = np.load(path)
            out[s] = {n: (z[f"{n}_p"], z[f"{n}_rk"]) for n in S["eval"]}
            continue
        f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if cfg["absolute"] else 0)
        net = S2.net_from_config(cfg)
        net.load_state_dict(torch.load(os.path.join(OUT, "models", f"stage2_{tag}_seed{s}.pt"),
                                       map_location="cpu"))
        net.to(S2.DEVICE)
        t0, arr = time.time(), {}
        for n in S["eval"]:
            p, rk, _, _ = S2.predict(net, *S[n], cfg["absolute"])
            arr[f"{n}_p"], arr[f"{n}_rk"] = p.astype(np.float32), rk.astype(np.int8)
        np.savez_compressed(path, **arr)
        out[s] = {n: (arr[f"{n}_p"], arr[f"{n}_rk"]) for n in S["eval"]}
        log(f"{tag} seed {s}: predictions ({time.time() - t0:.0f} s)")
    return out


# --------------------------------------------------------------------------- #
# event recall vs false alarms
# --------------------------------------------------------------------------- #
def event_curve(split, h, p, mode="exact"):
    """[(thr, recall, fa_per_min)] over a grid of this split's score quantiles."""
    k = D.h_steps(h)
    grid = np.unique(np.quantile(p, 1 - np.logspace(-4.5, np.log10(0.5), N_THR)))
    pts = []
    for thr in grid:
        e = M.event_metrics(split, k, p >= thr, mode=mode)
        pts.append((float(thr), e["event_recall"], e["false_alarms_per_min"]))
    return pts


def recall_at(pts, fa):
    ok = [r for _, r, f in pts if f <= fa]
    return max(ok) if ok else 0.0


def thr_at(pts, fa):
    """Lowest threshold (max recall) whose false alarms/min are <= fa (val curve)."""
    ok = [t for t, _, f in pts if f <= fa]
    return min(ok) if ok else max(t for t, _, _ in pts)


def event_rows(S, preds_by_seed):
    """{split: {h: {"curve@1":[..seeds], "curve@5":..., "val@1": [(recall, fa)], ...}}}"""
    out = {}
    for s, P in preds_by_seed.items():
        for j, h in enumerate(D.HORIZONS_MS):
            val_pts = event_curve(S["val"][0], h, P["val"][0][:, j])
            thr = {fa: thr_at(val_pts, fa) for fa in FA_TARGETS}
            for n in S["eval"]:
                sp = S[n][0]
                pts = val_pts if n == "val" else event_curve(sp, h, P[n][0][:, j])
                r = out.setdefault(n, {}).setdefault(h, {})
                for fa in FA_TARGETS:
                    r.setdefault(f"curve@{fa:g}", []).append(recall_at(pts, fa))
                    e = M.event_metrics(sp, D.h_steps(h), P[n][0][:, j] >= thr[fa])
                    r.setdefault(f"val@{fa:g}", []).append(
                        (e["event_recall"], e["false_alarms_per_min"]))
        log(f"  event curves seed {s} done")
    return out


# --------------------------------------------------------------------------- #
# latency
# --------------------------------------------------------------------------- #
def latency(cfg, S):
    """Median / p99 ms per call: features (measure + step_features) and model forward,
    for 1, 8 and 64 UEs, with 1 and THREADS torch threads (CPU)."""
    import torch
    import seq as Q
    import stage2 as S2
    f_in = Q.N_STEP_FEATURES + (Q.N_ABS_FEATURES if cfg["absolute"] else 0)
    net = S2.net_from_config(cfg).cpu().eval()
    bank = S["val"][1]
    if bank.device.type != "cpu":
        bank.to("cpu")
    hb = bool(cfg.get("hand_names"))
    if hb and bank.hand is None:      # hybrid: hand-crafted inputs, train standardization
        bank.add_hand([S["val"][0]], cfg["hand_names"], np.asarray(cfg["hand_mean"], np.float32),
                      np.asarray(cfg["hand_std"], np.float32))
    res = {}
    for th in sorted({1, THREADS}):
        torch.set_num_threads(th)
        U = cfg.get("n_ue")
        for B in ((1, 8, 64) if not U else (U, 8 * U)):     # multi-UE: whole groups
            idx = bank.index[torch.arange(1000, 1000 + B)]
            tf, tm = [], []
            with torch.no_grad():
                for it in range(60):
                    t0 = time.perf_counter()
                    x = Q.step_features(Q.measure(bank, idx, hand=hb), cfg["absolute"])
                    t1 = time.perf_counter()
                    net(x)
                    t2 = time.perf_counter()
                    if it >= 10:
                        tf.append(t1 - t0)
                        tm.append(t2 - t1)
            tot = np.array(tf) + np.array(tm)
            res[f"threads{th}_ues{B}"] = dict(
                features_ms=1e3 * float(np.median(tf)), model_ms=1e3 * float(np.median(tm)),
                total_ms=1e3 * float(np.median(tot)), total_p99_ms=1e3 * float(np.percentile(tot, 99)),
                per_ue_ms=1e3 * float(np.median(tot)) / B)
    torch.set_num_threads(THREADS)
    return res


# --------------------------------------------------------------------------- #
# LightGBM refit (seed 0) for the event rows
# --------------------------------------------------------------------------- #
def lgb_predictions(S, train_names):
    import ablation as A
    import features as F
    import stage1 as S1
    path = os.path.join(OUT, "preds", f"lgb_reference{runspec.train_suffix(train_names)}_seed0.npz")
    groups = ("all", "relative_only")
    if os.path.exists(path):
        z = np.load(path)
        return {g: {n: (z[f"{g}_{n}"], None) for n in S["eval"]} for g in groups}
    choices = json.load(open(os.path.join(os.path.dirname(__file__), "stage1_choices.json")))["choices"]
    X, tg = {}, {}
    names = None
    for n in train_names + S["eval"]:
        sp = D.load_split(n) if n in train_names else S[n][0]
        X[n], names = F.split_features(sp)
        tg[n] = {h: sp.targets(h)["drop"] for h in D.HORIZONS_MS}
        log(f"  lgb features {n}: {X[n].shape}")
    G = A.groups(names)
    arr = {}
    for g in groups:
        ix = [names.index(c) for c in G[g]]
        Xtr = np.concatenate([X[n][:, ix] for n in train_names])
        for n in S["eval"]:
            arr[f"{g}_{n}"] = np.zeros((len(X[n]), len(D.HORIZONS_MS)), np.float32)
        for j, h in enumerate(D.HORIZONS_MS):
            ytr = np.concatenate([tg[n][h] for n in train_names])
            b = S1.lgb_fit(choices[f"drop_params_{h}"], Xtr, ytr, X["val"][:, ix],
                           tg["val"][h], 0, "binary")
            for n in S["eval"]:
                arr[f"{g}_{n}"][:, j] = b.predict(X[n][:, ix], num_iteration=b.best_iteration)
            log(f"  lgb {g} h={h} ({b.best_iteration} it)")
    np.savez_compressed(path, **arr)
    return {g: {n: (arr[f"{g}_{n}"], None) for n in S["eval"]} for g in groups}


# --------------------------------------------------------------------------- #
def ms(v):
    a = np.asarray(v, dtype=float)
    return {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a))}


def table_rows(tag, F, ev):
    """Per split and horizon: the metrics of the per-seed result files + event rows."""
    rows = {}
    for n in F[next(iter(F))]["results"]:
        for h in D.HORIZONS_MS:
            per = [F[s]["results"][n][str(h)] for s in F]
            on = [r["blockage"]["onset"] for r in per]
            row = dict(prevalence=ms([o["prevalence"] for o in on]),
                       pr_auc=ms([o["pr_auc"] for o in on]),
                       norm_ap=ms([o["norm_ap"] for o in on]),
                       beam_top1=ms([r["beam"]["top1"] for r in per]),
                       beam_top3=ms([r["beam"]["top3"] for r in per]),
                       serving_mae_db=ms([r["serving_snr_mae_db"] for r in per]),
                       best_mae_db=ms([r["best_snr_mae_db"] for r in per]))
            if ev is not None:
                e = ev[n][h]
                for fa in FA_TARGETS:
                    row[f"recall_curve_fa{fa:g}"] = ms(e[f"curve@{fa:g}"])
                    row[f"recall_valthr_fa{fa:g}"] = ms([x[0] for x in e[f"val@{fa:g}"]])
                    row[f"fa_valthr_fa{fa:g}"] = ms([x[1] for x in e[f"val@{fa:g}"]])
            rows.setdefault(n, {})[h] = row
    return rows


def selection(F):
    sc = []
    for s, f in F.items():
        sel = f["config"]["select_splits"]
        sc.append(float(np.mean([np.mean([f["results"][n][str(h)]["blockage"]["onset"]["norm_ap"]
                                          for h in D.HORIZONS_MS]) for n in sel])))
    return sc


def plot_curves(F_by_tag, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sel = F_by_tag[next(iter(F_by_tag))][0]["config"]["select_splits"]
    panels = [("score", "selection score (stride 5)")] + \
             [(f"split:{n}", f"{n}: onset norm. AP") for n in sel] + [("loss", "train loss")]
    fig, axs = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.3))
    for tag, F in F_by_tag.items():
        model = F[0]["config"]["model"]
        c = COLORS.get(model, "#555555")
        for s, f in F.items():
            hist = [h for h in f["seed"]["history"] if h["phase"] == "task"]
            ep = [h["epoch"] for h in hist]
            for ax, (key, _) in zip(axs, panels):
                y = ([h["score"] for h in hist] if key == "score" else
                     [h["loss"] for h in hist] if key == "loss" else
                     [h["per_split"][key.split(":")[1]] for h in hist])
                ax.plot(ep, y, color=c, lw=1.4, alpha=0.85, label=model if s == 0 else None)
                if key == "score":
                    b = f["seed"]["best_epoch"]
                    ax.plot(ep[b], y[b], "o", ms=5, color=c, mec="white", mew=1.2)
    for ax, (key, title) in zip(axs, panels):
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("epoch", fontsize=8)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Stage-2 learning curves (train + train_gen, 3 seeds each; dot = best epoch "
                 "kept by early stopping)", fontsize=9)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=120)


# --------------------------------------------------------------------------- #
# markdown report (docs/phase1-model.md §7)
# --------------------------------------------------------------------------- #
def fmt(v, d=3, pct=False):
    if v is None:
        return "–"
    if isinstance(v, dict):
        m, sd = v["mean"], v["std"]
        return (f"{100 * m:.0f} ± {100 * sd:.0f}" if pct else f"{m:.{d}f} ± {sd:.{d}f}")
    return f"{100 * v:.0f}" if pct else f"{v:.{d}f}"


def curve_stats(F):
    """Learning-curve summary per seed (task phase): best epoch, train loss at best / last,
    val_gen at best, mean of the last 5 epochs, max and its epoch."""
    out = []
    for f in F.values():
        H = [h for h in f["seed"]["history"] if h["phase"] == "task"]
        b = int(np.argmax([h["score"] for h in H]))
        vg = [h["per_split"].get("val_gen", np.nan) for h in H]
        out.append(dict(best=b, epochs=len(H), loss_best=H[b]["loss"], loss_last=H[-1]["loss"],
                        vg_best=vg[b], vg_last5=float(np.mean(vg[-5:])), vg_max=float(np.max(vg)),
                        vg_argmax=int(np.argmax(vg)), sec=float(np.mean([h["sec"] for h in H]))))
    return out


def report(name):
    C = json.load(open(os.path.join(OUT, f"stage2_compare_{name}.json")))
    lgbp = os.path.join(OUT, "stage2_lgb_reference" + runspec.train_suffix(
        C["models"][C["tags"][0]]["train_splits"]) + ".json")
    L = json.load(open(lgbp)) if os.path.exists(lgbp) else None
    tags, sel = C["tags"], C["select_splits"]
    M_ = C["models"]
    short = {t: M_[t]["model"].upper().replace("CNNGRU", "CNN+GRU") for t in tags}
    lname = {"lgb_all": "LGB all", "lgb_relative_only": "LGB rel.", "all": "LGB all",
             "relative_only": "LGB rel."}
    splits = list(M_[tags[0]]["rows"])
    p = print

    def nap_mean(t, n):
        return float(np.mean([M_[t]["rows"][n][str(h)]["norm_ap"]["mean"] for h in D.HORIZONS_MS]))

    p("**Selection (pre-registered rule: mean onset normalized AP over " + ", ".join(sel)
      + " and the 3 horizons; stride 1; mean ± std over 3 seeds)**\n")
    p("| model | params | selection score | " + " | ".join(sel) + " | test_etoile (dev) | best epoch | epochs run |")
    p("|---|---|---|" + "---|" * (len(sel) + 3))
    for t in tags:
        m = M_[t]
        p(f"| {short[t]} | {m['params'] / 1e3:.0f} k | **{fmt(m['selection_ms'], 4)}** | "
          + " | ".join(f"{nap_mean(t, n):.3f}" for n in sel)
          + f" | {nap_mean(t, 'test_etoile'):.3f} | {m['best_epoch']} | {m['epochs_run']} |")
    if L:
        for k, R in L["results"].items():
            nm = lambda n: np.mean([R[n][h]["blockage"]["onset"]["norm_ap"]["mean"] for h in R[n]])  # noqa: E731
            p(f"| {lname.get(k, k)} (ref.) | – | {L['selection_score'][k]:.4f} | "
              + " | ".join(f"{nm(n):.3f}" for n in sel) + f" | {nm('test_etoile'):.3f} | – | – |")
    p("\n**Differences vs seed spread** (|Δ| > std₁ + std₂ counts as beyond the spread)\n")
    p("| pair | Δ selection | std₁ + std₂ | beyond spread |")
    p("|---|---|---|---|")
    for k, v in C["pairwise"].items():
        a, b = k.split(" - ")
        p(f"| {short[a]} − {short[b]} | {v['diff']:+.4f} | {v['std_sum']:.4f} | "
          f"{'yes' if v['beyond_seed_spread'] else 'no'} |")

    def lgb_cell(n, h, key):
        if not L:
            return []
        return [fmt(L["results"][g][n][str(h)]["blockage"]["onset"][key])
                if n in L["results"][g] else "–" for g in L["results"]]

    for key, title in (("pr_auc", "Onset PR-AUC"), ("norm_ap", "Onset normalized AP (lift over prevalence)")):
        p(f"\n**{title}, per split and horizon (mean ± std over seeds)**\n")
        cols = [short[t] for t in tags] + ([lname[g] for g in L["results"]] if L else [])
        p("| split | h ms | prevalence | " + " | ".join(cols) + " |")
        p("|---|---|---|" + "---|" * len(cols))
        for n in splits:
            for h in D.HORIZONS_MS:
                r0 = M_[tags[0]]["rows"][n][str(h)]
                p(f"| {n}{' (dev)' if n == 'test_etoile' else ''} | {h} | {r0['prevalence']['mean']:.4f} | "
                  + " | ".join(fmt(M_[t]["rows"][n][str(h)][key]) for t in tags)
                  + (" | " + " | ".join(lgb_cell(n, h, key)) if L else "") + " |")
    if "recall_curve_fa1" in M_[tags[0]]["rows"][splits[0]][str(D.HORIZONS_MS[0])]:
        p("\n**Event recall (%) at ≤ 1 and ≤ 5 false alarms per UE-minute** (threshold swept on "
          "each split: descriptive; LightGBM seed 0)\n")
        lg = C.get("lgb_events", {})
        cols = [short[t] for t in tags] + [lname[g] for g in lg]
        p("| split | h ms | " + " | ".join(f"{c} @1" for c in cols) + " | "
          + " | ".join(f"{c} @5" for c in cols) + " |")
        p("|---|---|" + "---|" * (2 * len(cols)))
        for n in splits:
            for h in D.HORIZONS_MS:
                cells = []
                for fa in ("1", "5"):
                    cells += [fmt(M_[t]["rows"][n][str(h)][f"recall_curve_fa{fa}"], pct=True) for t in tags]
                    cells += [fmt(lg[g][n][str(h)][f"curve@{fa}"], pct=True) if n in lg[g] else "–"
                              for g in lg]
                p(f"| {n}{' (dev)' if n == 'test_etoile' else ''} | {h} | " + " | ".join(cells) + " |")
        t0 = tags[int(np.argmax([M_[t]["selection_ms"]["mean"] for t in tags]))]
        p(f"\n**{short[t0]}: thresholds fixed on val for 1 and 5 false alarms/UE-min, applied to "
          "every split** (event recall %, realized false alarms/UE-min)\n")
        p("| split | h ms | recall @ val-1 | FA/min | recall @ val-5 | FA/min |")
        p("|---|---|---|---|---|---|")
        for n in splits:
            for h in D.HORIZONS_MS:
                r = M_[t0]["rows"][n][str(h)]
                p(f"| {n}{' (dev)' if n == 'test_etoile' else ''} | {h} | {fmt(r['recall_valthr_fa1'], pct=True)} | "
                  f"{fmt(r['fa_valthr_fa1'], 1)} | {fmt(r['recall_valthr_fa5'], pct=True)} | "
                  f"{fmt(r['fa_valthr_fa5'], 1)} |")
    p("\n**Beam re-ranking and SNR (mean ± std over seeds)**: top-1 / top-3 (%), serving / best "
      "SNR MAE (dB)\n")
    p("| split | h ms | " + " | ".join(f"{short[t]} top-1 / top-3" for t in tags) + " | "
      + " | ".join(f"{short[t]} MAE serv. / best" for t in tags) + " |")
    p("|---|---|" + "---|" * (2 * len(tags)))
    for n in splits:
        for h in D.HORIZONS_MS:
            rr = [M_[t]["rows"][n][str(h)] for t in tags]
            p(f"| {n}{' (dev)' if n == 'test_etoile' else ''} | {h} | "
              + " | ".join(f"{100 * r['beam_top1']['mean']:.1f} / {100 * r['beam_top3']['mean']:.1f}" for r in rr)
              + " | " + " | ".join(f"{r['serving_mae_db']['mean']:.2f} / {r['best_mae_db']['mean']:.2f}" for r in rr)
              + " |")
    if "latency" in M_[tags[0]]:
        p("\n**CPU cost** (median ms per call, features + model; p99 in brackets; "
          "this PC, WSL)\n")
        keys = list(M_[tags[0]]["latency"])
        p("| model | params | " + " | ".join(k.replace("threads", "").replace("_ues", " thr, ") + " UEs" for k in keys) + " | per UE @ 64 UEs, 1 thr |")
        p("|---|---|" + "---|" * (len(keys) + 1))
        for t in tags:
            lt = M_[t]["latency"]
            p(f"| {short[t]} | {M_[t]['params'] / 1e3:.0f} k | "
              + " | ".join(f"{lt[k]['total_ms']:.1f} ({lt[k]['total_p99_ms']:.1f})" for k in keys)
              + f" | {lt['threads1_ues64']['per_ue_ms']:.2f} |")
    p("\n**Learning curves** (task phase, mean over seeds; val_gen = onset normalized AP at "
      "stride 5)\n")
    p("| model | best epoch | train loss at best / last | val_gen at best | val_gen max (epoch) | "
      "val_gen last 5 epochs | s/epoch (T4) |")
    p("|---|---|---|---|---|---|---|")
    for t in tags:
        cs = curve_stats(seed_files(t, C["seeds"]))
        mean = lambda k: np.mean([c[k] for c in cs])  # noqa: E731
        p(f"| {short[t]} | {[c['best'] for c in cs]} | {mean('loss_best'):.3f} / {mean('loss_last'):.3f} | "
          f"{mean('vg_best'):.3f} | {mean('vg_max'):.3f} ({[c['vg_argmax'] for c in cs]}) | "
          f"{mean('vg_last5'):.3f} | {mean('sec'):.0f} |")


# --------------------------------------------------------------------------- #
# selection rules: pre-registered vs the corrected rule (declared 2026-12-22, after the
# train_gen ablation showed the pre-registered mean is nearly blind to generalization)
# --------------------------------------------------------------------------- #
GEO_FLOOR = runspec.GEO_FLOOR   # a split at (or below) chance contributes log(0.001)


def split_scores(per_split):
    """{split: [per-seed onset normalized AP, mean over horizons]} -> per-seed rule scores
    (runspec.combine, the same code as early stopping in stage2.py)."""
    sel = list(per_split)
    k = len(per_split[sel[0]])
    seed = [{n: per_split[n][i] for n in sel} for i in range(k)]
    return dict(
        pre_registered=[runspec.combine(d, "mean") for d in seed],
        geometric=[runspec.combine(d, "geometric") for d in seed],
        worst_split=[float(min(per_split[n][i] for n in sel)) for i in range(k)])


def rules(tags, seeds, lgb_name):
    """Ranking of the stage-2 tags and the LightGBM references under each rule."""
    H = [str(h) for h in D.HORIZONS_MS]
    rows = {}
    for t in tags:
        F = seed_files(t, seeds)
        sel = F[seeds[0]]["config"]["select_splits"]
        ps = {n: [float(np.mean([F[s]["results"][n][h]["blockage"]["onset"]["norm_ap"] for h in H]))
                  for s in seeds] for n in sel}
        rows[t] = dict(split_scores(ps), per_split={n: float(np.mean(v)) for n, v in ps.items()},
                       train=F[seeds[0]]["config"]["train_splits"])
    p = os.path.join(OUT, lgb_name)
    if os.path.exists(p):
        L = json.load(open(p))["results"]
        for g, R in L.items():
            ps = {n: [float(np.mean([R[n][h]["blockage"]["onset"]["norm_ap"]["mean"] for h in H]))]
                  for n in sel}
            rows[g] = dict(split_scores(ps), per_split={n: v[0] for n, v in ps.items()},
                           train=None)
    f = lambda v: f"{np.mean(v):.4f} ± {np.std(v):.4f}" if len(v) > 1 else f"{v[0]:.4f}"  # noqa: E731
    print("| model | training data | " + " | ".join(sel) + " | pre-registered (mean) | "
          "**corrected (geometric mean)** | worst split |")
    print("|---|---|" + "---|" * (len(sel) + 3))
    for t, r in sorted(rows.items(), key=lambda kv: -np.mean(kv[1]["geometric"])):
        data = ("train + train_gen" if r["train"] and "train_gen" in r["train"]
                else "train (canyon)" if r["train"] else "train + train_gen (ref.)")
        print(f"| {t} | {data} | " + " | ".join(f"{r['per_split'][n]:.3f}" for n in sel)
              + f" | {f(r['pre_registered'])} | **{f(r['geometric'])}** | {f(r['worst_split'])} |")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--name", default="gen")
    ap.add_argument("--no-events", action="store_true", help="skip inference and event rows")
    ap.add_argument("--lgb", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--no-sweep", action="store_true",
                    help="skip the reduced-sweep metric (re-inference at 40/80/160 ms sweeps)")
    ap.add_argument("--report", action="store_true",
                    help="only print the markdown tables of stage2_compare_<name>.json")
    ap.add_argument("--rules", action="store_true",
                    help="only print the ranking of --tags (+ LightGBM refs) under each "
                         "selection rule, from the per-seed result files")
    a = ap.parse_args(argv)
    if a.report:
        report(a.name)
        return
    if a.rules:
        rules(a.tags, a.seeds, "stage2_lgb_reference_gen.json")
        return
    import stage2 as S2
    F_by_tag = {t: seed_files(t, a.seeds) for t in a.tags}
    cfg0 = F_by_tag[a.tags[0]][a.seeds[0]]["config"]
    out = dict(tags=a.tags, seeds=a.seeds, select_splits=cfg0["select_splits"],
               fa_targets=FA_TARGETS, models={})
    S, P_all = None, {}
    if not a.no_events or a.lgb:
        S = S2.load_all(False, False)
    for t, F in F_by_tag.items():
        cfg = F[a.seeds[0]]["config"]
        ev = None
        if not a.no_events:
            P = predictions(t, a.seeds, S, cfg)
            diff = max(abs(onset_nap(S[n][0].targets(h)["drop"][S[n][0].drop_now() == 0],
                                     P[s][n][0][S[n][0].drop_now() == 0, j])
                           - F[s]["results"][n][str(h)]["blockage"]["onset"]["norm_ap"])
                       for s in a.seeds for n in S["eval"] for j, h in enumerate(D.HORIZONS_MS))
            log(f"{t}: CPU re-inference vs result files, max |d norm AP| = {diff:.2e}")
            ev = event_rows(S, P)
            P_all[t] = P
        sc = selection(F)
        out["models"][t] = dict(
            model=cfg["model"], absolute=cfg["absolute"], train_splits=cfg["train_splits"],
            params=F[a.seeds[0]]["seed"]["params"], selection=sc, selection_ms=ms(sc),
            best_epoch=[F[s]["seed"]["best_epoch"] for s in a.seeds],
            epochs_run=[F[s]["seed"]["epochs_run"] for s in a.seeds],
            train_min=[F[s]["seed"]["seconds"] / 60 for s in a.seeds],
            device=cfg.get("device"), rows=table_rows(t, F, ev),
            reinference_max_dnap=None if a.no_events else float(diff))
        if S is not None:
            out["models"][t]["latency"] = latency(cfg, S)
        log(f"{t}: selection {np.mean(sc):.4f} ± {np.std(sc):.4f}")
    tags = list(out["models"])
    out["pairwise"] = {}
    for i, x in enumerate(tags):
        for y in tags[i + 1:]:
            mx, my = out["models"][x]["selection_ms"], out["models"][y]["selection_ms"]
            d = mx["mean"] - my["mean"]
            out["pairwise"][f"{x} - {y}"] = dict(diff=d, std_sum=mx["std"] + my["std"],
                                                 beyond_seed_spread=abs(d) > mx["std"] + my["std"])
    if a.lgb:
        train_names = cfg0["train_splits"]
        L = lgb_predictions(S, train_names)
        out["lgb_events"] = {g: {n: {h: {f"curve@{fa:g}": recall_at(
            event_curve(S[n][0], h, L[g][n][0][:, j]), fa) for fa in FA_TARGETS}
            for j, h in enumerate(D.HORIZONS_MS)} for n in S["eval"]} for g in L}
        P_all["lgb_all"] = {0: L["all"]}
    if P_all:   # end-to-end proactive beam switching, the standard metric (§7.11)
        import proactive
        res = proactive.evaluate(S, P_all)
        json.dump(res, open(os.path.join(OUT, f"proactive_{a.name}.json"), "w"), indent=1)
        log(f"wrote proactive_{a.name}.json (print: proactive.py --report --name {a.name})")
    if not a.no_events and not a.no_sweep:   # reduced sweep (§7.12), every neural model
        import reduced_sweep
        res = reduced_sweep.run(a.tags, a.seeds, reduced_sweep.PERIODS)
        json.dump(res, open(os.path.join(OUT, f"reduced_sweep_{a.name}.json"), "w"), indent=1)
        log(f"wrote reduced_sweep_{a.name}.json (print: reduced_sweep.py --report --name {a.name})")
    path = os.path.join(OUT, f"stage2_compare_{a.name}.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    log(f"wrote {path}")
    if not a.no_plot:
        plot_curves(F_by_tag, FIG)
        log(f"wrote {FIG}")


if __name__ == "__main__":
    main()
