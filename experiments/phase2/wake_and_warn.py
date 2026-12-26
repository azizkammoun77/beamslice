#!/usr/bin/env python3
"""Use cases A (sleeping gNB 2) and B (robot warning), docs/phase2-design.md §9.

Protocol, sources and win rule: §9.1, committed before any result. Trace level: gNB 1 = the
stored Sionna runs (10 ms), gNB 2 = trace_backup.py (100 ms blocks, only where gNB 1 is lost),
frozen 20-scene model = cached 0.6 LightGBM + 0.4 TCN probabilities. Operating points at
equal false-alarm rates are interpolated between neighbouring thresholds (the reported SNR is
quantized, so a rule cannot hit a rate exactly); same treatment for the model.

  python experiments/phase2/wake_and_warn.py   -> results/phase2/backup/results.{pkl,json}; tables: wake_report.py
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "beam", "model"))
import data as D  # noqa: E402
import runspec  # noqa: E402

BK = os.path.join(HERE, "..", "results", "phase2", "backup")
THR, DT, T0, T1 = -5.0, 10, 100, 5900
HELD_OUT, SELECT = ["test_cars", "test_seen", "test_etoile"], ["val_gen", "val_shift"]
SCENES = HELD_OUT + SELECT
SEEDS, BUDGETS, PRIMARY = (0, 1, 2), (0.5, 1.0, 2.0, 5.0), 1.0
NET, W = "tcn_win2_handabs_gen_geo", (0.6, 0.4)
RNG_BOOT, N_BOOT = 0, 2000

# ---- 3GPP values (TR 38.864 V18.1.0 Tables 5.1-3/4/5, Set 3; TS 38.133 8.17.2; TS 38.331 12.1-1) ----
SSB_MS = 64 * 4 * (1 / 112)                       # 64 beams x 4 symbols, 112 symbols per ms at 120 kHz
def dl(p3, p4, sf): return p3 + (0.4 + 0.6 * sf) * (p4 - p3)      # noqa: E302,E704  partial-band DL power
CAT = {1: dict(deep=1, light=25, micro=38, dl=152), 2: dict(deep=1, light=2.1, micro=3, dl=17.6)}
def avg(base, cat, period):                       # noqa: E302  state + one SSB burst per period
    c = CAT[cat]
    return base + (dl(c["micro"], c["dl"], 28.8 / 100) - base) * SSB_MS / period
CONF = {   # sleep power (average), extra energy per sleep cycle, ramp-up ms, wake-up time ms, horizon index
    "A1": dict(cat=1, sleep=avg(1, 1, 160) + 1000 / 160, e=1000, ramp=25, wake=68, h=1),
    "A2": dict(cat=1, sleep=1.0, e=1000, ramp=25, wake=548, h=2),
    "A3": dict(cat=2, sleep=avg(3, 2, 160), e=0, ramp=0, wake=64, h=1),
    "A4": dict(cat=2, sleep=2.1, e=1088, ramp=320, wake=843, h=2),
}


def back(x, n):
    """True if x was set at any of the last n steps or now (causal hold)."""
    c = np.cumsum(np.pad(x.astype(np.int32), ((n + 1, 0), (0, 0))), 0)
    return (c[n + 1:] - c[:-(n + 1)]) > 0


def ahead(x, n):
    return back(x[::-1], n)[::-1]


def runs_of(b):
    """(start, end) inclusive of the True runs of a 1-D array."""
    e = np.diff(np.concatenate([[0], b.astype(np.int8), [0]]))
    return np.flatnonzero(e == 1), np.flatnonzero(e == -1) - 1


def lag(x, n):
    return np.concatenate([np.repeat(x[:1], n, 0), x[:-n]])


def roll(x, n, f):
    v = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.repeat(x[:1], n - 1, 0), x]), n, axis=0)
    return f(v, axis=-1)


def rules(d):
    """Non-AI scores (higher = more alarming) from what the gNB measures."""
    s, od = d["serving_obs"].astype(float), d["obs_drop"].astype(bool)
    since = np.full(s.shape, 1e4)
    for t in range(1, len(s)):
        since[t] = np.where(od[t - 1] & ~od[t], 0, since[t - 1] + 1)
    return {"low level": -s, "below 1 s max": roll(s, 100, np.max) - s,
            "below 3 s median": roll(s[::1], 300, np.median) - s,
            "slope 50 ms": lag(s, 5) - s, "slope 200 ms": lag(s, 20) - s,
            "std 500 ms": roll(s, 50, np.std), "own drop just ended": -since,
            "others in a drop": (od.sum(1, keepdims=True) - od).astype(float)}


def load(split, trace=True):
    sp = D.load_split(split)
    P = {}
    for s in SEEDS:
        a = np.load(os.path.join(runspec.OUT, "preds", f"lgb_window_gen_seed{s}.npz"))[split]
        b = np.load(os.path.join(runspec.OUT, "preds", f"stage2_{NET}_seed{s}.npz"))[f"{split}_p"]
        P[s] = W[0] * a + W[1] * b
    out = []
    for r, d in enumerate(sp.runs):
        T, U = d["best_snr"].shape
        x = dict(split=split, run=r, low=d["best_snr"] < THR, obs=d["obs_drop"].astype(bool), score=rules(d))
        m = sp.index[:, 0] == r
        for j in (1, 2):
            for s in SEEDS:
                a = np.full((T, U), -np.inf)
                a[sp.index[m, 2], sp.index[m, 1]] = P[s][m, j]
                x["score"][f"model h{j} s{s}"] = a
        for k in x["score"]:                                # same times for every score
            x["score"][k] = np.where(np.isfinite(x["score"]["model h1 s0"]), x["score"][k], -np.inf)
        if trace:
            z = np.load(os.path.join(BK, f"{split}_run{r}.npz"))
            ok2 = np.where(np.isnan(z["s2"]), True, z["s2"] >= THR)
            x["ok2"] = np.repeat(ok2, 10, 0)[:T]
        out.append(x)
    return out


def alarms(x, key, thr, hold):
    """Warning state: score alarms outside a measured drop, held, kept up while a drop goes on."""
    raw = (x["score"][key] >= thr) & ~x["obs"]
    w = back(raw, hold)
    for u in range(w.shape[1]):
        s, e = runs_of(x["obs"][:, u])
        for a, b in zip(s, e):
            if a > 0 and w[a - 1, u]:
                w[a:b + 1, u] = True
    return w


def lost_time(dur, v, acc=1.0, floor=0.0):
    """Seconds lost by one slowdown of dur seconds (brake at acc, then accelerate at acc)."""
    d = np.maximum(dur, floor)
    return np.where(d >= v / acc, d, acc * d ** 2 / v)


def warn_stats(x, w):
    """Use case B + false alarms, one run: counts to be summed over runs."""
    fa = n_ep = t_f = t_f1 = t_f2 = t_fm = t_a = 0
    ev = w50 = w100 = w200 = w70 = wu = 0
    for u in range(w.shape[1]):
        low = x["low"][:, u]
        s, e = runs_of(w[:, u])
        for a, b in zip(s, e):
            if a < T0 or a >= T1:
                continue
            n_ep += 1
            dur = (b - a + 1) * DT / 1000
            t_a += float(lost_time(dur, 1.5))
            if not low[a:b + 21].any():
                fa += 1
                t_f += float(lost_time(dur, 1.5)); t_f1 += float(lost_time(dur, 1.0))
                t_f2 += float(lost_time(dur, 2.0)); t_fm += float(lost_time(dur, 1.5, floor=2.0))
        on, _ = runs_of(low)
        wd = w[:, u] | back(x["obs"][:, u:u + 1], 20)[:, 0]          # with the measured drop as a warning
        for f in on:
            if f < T0 or f >= T1 or low[max(0, f - 100):f].any():
                continue
            ev += 1
            n = f - 1 - (np.flatnonzero(~w[:f, u])[-1] if (~w[:f, u]).any() else -1)
            m = f - 1 - (np.flatnonzero(~wd[:f])[-1] if (~wd[:f]).any() else -1)
            w50 += n >= 5; w70 += n >= 7; w100 += n >= 10; w200 += n >= 20; wu += m >= 10
    U = w.shape[1]
    return dict(min=U * (T1 - T0) * DT / 6e4, fa=fa, ep=n_ep, ev=ev, w50=w50, w70=w70, w100=w100, w200=w200,
                wu=wu, t_false=t_f, t_false_v1=t_f1, t_false_v2=t_f2, t_false_min2=t_fm, t_all=t_a)


def serve(x, want, wake_ms, conf, always=False):
    """Use case A, one run. want [T, U]: leg requested (its start = decision time)."""
    c = CAT[conf["cat"]]
    T, U = want.shape
    k = 0 if always else math.ceil(wake_ms / DT)
    usable = want.copy()
    if k:
        for u in range(U):
            for a in runs_of(want[:, u])[0]:
                usable[a:a + k, u] = False
        usable &= want
    ok = ~x["low"] | (usable & x["ok2"])
    bad, durs = ~ok[T0:T1], []
    for u in range(U):
        s, e = runs_of(bad[:, u])
        durs += list((e - s + 1) * DT)
    p_on = avg(c["micro"], conf["cat"], 20)
    p_leg = (c["dl"] - c["micro"]) * 2 / 224                          # 2 DL symbols every 2 ms per served robot
    awake = back(want.any(1, keepdims=True), 20)[:, 0]
    n_wake = n_false = 0
    if always:
        energy = (T1 - T0) * p_on
    else:
        aw = awake[T0:T1]
        energy = np.where(aw, p_on, conf["sleep"]).sum()
        for a, b in zip(*runs_of(aw)):
            n_wake += 1
            r = min(conf["ramp"] / DT, b - a + 1)
            energy += conf["e"] / DT - r * (p_on - conf["sleep"])
            n_false += not x["low"][T0 + a:T0 + b + 21].any()
    energy += usable[T0:T1].sum() * p_leg
    nw = (T1 - T0) // 10
    return dict(hours=U * (T1 - T0) * DT / 3.6e6, cell_h=(T1 - T0) * DT / 3.6e6, n_int=len(durs),
                dur=float(np.sum(durs)), windows=nw * U, viol=int(bad.reshape(nw, 10, U).any(1).sum()),
                energy=float(energy), wakes=n_wake, false_wakes=n_false, long=int(np.sum(np.array(durs) >= 100)),
                awake=0.0 if always else float(awake[T0:T1].sum()), steps=T1 - T0), durs


def react(x, hold):
    return back(lag(x["obs"], 1), hold)


def oracle(x, wake_ms):
    return ahead(x["low"], math.ceil(wake_ms / DT))


def grid(runs, key):
    v = np.concatenate([x["score"][key][x["score"][key] > -np.inf] for x in runs])
    q = np.unique(np.quantile(v, 1 - np.logspace(-4.6, math.log10(0.6), 70)))[::-1]
    return np.concatenate([[np.inf], q])


def at_fa(fa, val, target):
    """val at the target false-alarm rate: linear interpolation at the first crossing."""
    i = np.flatnonzero(fa > target)
    if not len(i):
        return val[-1]
    i = i[0]
    w = (target - fa[i - 1]) / (fa[i] - fa[i - 1])
    return val[i - 1] + w * (val[i] - val[i - 1])


def _one(args):
    """One run, one score: {job: [counts per threshold]} (job None = warning statistics)."""
    x, key, g, jobs, hold = args
    rr = react(x, hold)
    out = {None: [], **{n: [] for n, _, _ in jobs}}
    for th in g:
        w = alarms(x, key, th, hold)
        out[None].append({f"b_{k}": v for k, v in warn_stats(x, w).items()})
        for n, conf, wake in jobs:
            out[n].append({f"a_{k}": v for k, v in serve(x, w | rr, wake, conf)[0].items()})
    return out


def sweep(runs, key, jobs, hold, pool):
    """{job: ({count name: array [run, thr]}, thresholds)}; every job also holds the b_ counts."""
    g = grid(runs, key)
    slim = [dict(low=x["low"], obs=x["obs"], ok2=x.get("ok2"), score={key: x["score"][key]}) for x in runs]
    R = pool.map(_one, [(x, key, g, jobs, hold) for x in slim])
    arr = lambda n: {k: np.array([[c[k] for c in r[n]] for r in R], float) for k in R[0][n][0]}  # noqa: E731
    base = arr(None)
    return {n: ({**base, **(arr(n) if n is not None else {})}, g) for n in [None] + [j[0] for j in jobs]}


def point(C, idx, target):
    """All summed counts of the runs idx at the target FA rate."""
    S = {k: v[idx].sum(0) for k, v in C.items()}
    fa = S["b_fa"] / S["b_min"]
    return {k: at_fa(fa, v, target) for k, v in S.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=SCENES)
    ap.add_argument("--hold-ms", type=int, default=200)
    ap.add_argument("--confs", nargs="+", default=["A1", "A2", "A3", "A4"])
    ap.add_argument("--wakes", type=int, nargs="*", default=[10, 30, 50, 100, 200, 300, 500, 1000])
    ap.add_argument("--rule", default=None, help="skip the rule selection")
    ap.add_argument("--name", default="results")
    a = ap.parse_args()
    hold = a.hold_ms // DT
    from multiprocessing import Pool
    pool = Pool(2)
    data = {s: load(s) for s in a.splits}
    val = load("val", trace=False)
    res = dict(hold_ms=a.hold_ms, conf=CONF, scenes={s: len(v) for s, v in data.items()})
    # ---- rule selection: selection scenes only (val, val_gen, munich), >= 70 ms at 1 FA/robot-min
    if a.rule is None:
        sel = {}
        for k in rules_names(val):
            tot = ev = 0
            for runs in (val, data["val_gen"], data["val_shift"]):
                C, _ = sweep(runs, k, [], hold, pool)[None]
                p = point(C, np.arange(len(runs)), PRIMARY)
                tot += p["b_w70"]; ev += p["b_ev"]
            sel[k] = tot / ev
        res["rule_selection"] = sel
        a.rule = max(sel, key=sel.get)
    res["rule"] = a.rule
    print("rule selection:", res.get("rule_selection"), "->", a.rule, flush=True)
    # ---- operating curves
    jobs = [(c, CONF[c], CONF[c]["wake"]) for c in a.confs] + [(f"w{w}", CONF["A1"], w) for w in a.wakes]
    hz = {n: conf["h"] if n in CONF else (1 if wake <= 200 else 2) for n, conf, wake in jobs}
    store = {n: {} for n, _, _ in jobs}
    for s, runs in data.items():
        sw_rule = sweep(runs, a.rule, jobs, hold, pool)
        sw = {(h, k): sweep(runs, f"model h{h} s{k}", [j for j in jobs if hz[j[0]] == h], hold, pool)
              for h in sorted(set(hz.values())) for k in SEEDS}
        for name, conf, wake in jobs:
            fixed = {}
            for st, fn in (("always on", lambda x: serve(x, react(x, hold), 0, conf, always=True)),
                           ("reactive", lambda x: serve(x, react(x, hold), wake, conf)),
                           ("oracle", lambda x: serve(x, oracle(x, wake), wake, conf)),
                           ("one gNB", lambda x: serve(x, np.zeros_like(x["low"]), wake, conf))):
                rr = [fn(x) for x in runs]
                fixed[st] = dict(C={k: np.array([r[0][k] for r in rr], float) for k in rr[0][0]},
                                 durs=[r[1] for r in rr])
            store[name][s] = dict(fixed=fixed, sweep=dict(rule=[sw_rule[name]],
                                                          model=[sw[hz[name], k][name] for k in SEEDS]))
        print("done", s, flush=True)
    # ---- secondary: thresholds fixed on val (canyon) at the primary rate, realized elsewhere
    res["val_fixed"] = {}
    for m, key in [("rule", a.rule)] + [(f"model s{k}", f"model h1 s{k}") for k in SEEDS]:
        C, g = sweep(val, key, [], hold, pool)[None]
        fa = C["b_fa"].sum(0) / C["b_min"].sum(0)
        th = g[max(0, int(np.argmax(fa > PRIMARY)) - 1)] if (fa > PRIMARY).any() else g[-1]
        for s, runs in data.items():
            ws = [warn_stats(x, alarms(x, key, th, hold)) for x in runs]
            t = {k: sum(q[k] for q in ws) for k in ws[0]}
            res["val_fixed"].setdefault(s, {})[m] = dict(fa=t["fa"] / t["min"], w100=t["w100"], ev=t["ev"])
    import pickle
    pickle.dump(dict(store=store, res=res, hold=hold), open(os.path.join(BK, f"{a.name}.pkl"), "wb"))
    json.dump(res, open(os.path.join(BK, f"{a.name}.json"), "w"), indent=1, default=float)


def rules_names(runs):
    return [k for k in runs[0]["score"] if not k.startswith("model")]


if __name__ == "__main__":
    main()
