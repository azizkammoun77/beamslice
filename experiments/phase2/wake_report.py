#!/usr/bin/env python3
"""Tables, bootstrap and win rule for wake_and_warn.py (docs/phase2-design.md §9.1).

  python experiments/phase2/wake_report.py [results] [--fa 1.0]
"""
import argparse
import os
import pickle

import numpy as np

import wake_and_warn as W

GROUPS = {"not used for selection": W.HELD_OUT, "used for selection": W.SELECT, "all scenes": W.SCENES}


def total(cell, scenes, st, fa, pick):
    """Summed counts of a strategy over scenes; pick[s] = run indices (bootstrap)."""
    out = {}
    for s in scenes:
        c = cell[s]
        if st in c["fixed"]:
            p = {f"a_{k}": v[pick[s]].sum() for k, v in c["fixed"][st]["C"].items()}
        else:
            ps = [W.point(C, pick[s], fa) for C, _ in c["sweep"][st]]
            p = {k: float(np.mean([q[k] for q in ps])) for k in ps[0]}
        for k, v in p.items():
            out[k] = out.get(k, 0) + v
    return out


def kpi(p, on=None):
    r = {}
    if "a_hours" in p:
        r.update(int_h=p["a_n_int"] / p["a_hours"], long_h=p["a_long"] / p["a_hours"], dur=p["a_dur"] / max(p["a_n_int"], 1e-9),
                 viol=100 * p["a_viol"] / p["a_windows"], false_w=p["a_false_wakes"] / p["a_cell_h"],
                 wakes=p["a_wakes"] / p["a_cell_h"], energy=100 * p["a_energy"] / (on or p)["a_energy"],
                 awake=100 * p["a_awake"] / p["a_steps"], lost_s_h=p["a_dur"] / 1000 / p["a_hours"])
    if "b_ev" in p:
        ev = max(p["b_ev"], 1e-9)
        r.update(w50=100 * p["b_w50"] / ev, w100=100 * p["b_w100"] / ev, w200=100 * p["b_w200"] / ev, wu=100 * p["b_wu"] / ev,
                 fa=p["b_fa"] / p["b_min"], t_false=p["b_t_false"] / p["b_min"], t_v1=p["b_t_false_v1"] / p["b_min"],
                 t_v2=p["b_t_false_v2"] / p["b_min"], t_min2=p["b_t_false_min2"] / p["b_min"], ev=p["b_ev"])
    return r


def boot(cell, scenes, a, b, fa, key, n):
    """Difference a - b of a KPI, 95 % interval over runs resampled within each scene."""
    rng = np.random.default_rng(W.RNG_BOOT)
    full = {s: np.arange(len(cell[s]["fixed"]["reactive"]["durs"])) for s in scenes}
    f = lambda pk: kpi(total(cell, scenes, a, fa, pk))[key] - kpi(total(cell, scenes, b, fa, pk))[key]  # noqa: E731
    d = [f({s: rng.choice(v, len(v)) for s, v in full.items()}) for _ in range(n)]
    return f(full), np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", nargs="?", default="results")
    ap.add_argument("--fa", type=float, default=W.PRIMARY)
    ap.add_argument("--boot", type=int, default=W.N_BOOT)
    a = ap.parse_args()
    z = pickle.load(open(os.path.join(W.BK, f"{a.name}.pkl"), "rb"))
    store, res = z["store"], z["res"]
    allr = {s: np.arange(n) for s, n in res["scenes"].items()}
    print(f"hold {res['hold_ms']} ms; best simple rule: {res['rule']} ({ {k: round(v, 3) for k, v in res.get('rule_selection', {}).items()} })")
    names = {"one gNB": "one gNB", "always on": "always on", "reactive": "sleep + reactive", "rule": f"sleep + rule", "model": "sleep + predictor", "oracle": "sleep + oracle"}
    order = list(names)
    print(f"\n## A. configuration A1, {a.fa:g} FA/robot-min\n")
    print("| scenes | strategy | interruptions /robot-h | >= 100 ms /robot-h | mean ms | violated windows % | gNB-2 energy % | false wake-ups /h | all wake-ups /h |\n|" + "---|" * 9)
    rows = {**{s: [s] for s in W.SCENES}, **GROUPS}
    for g, sc in rows.items():
        on = total(store["A1"], sc, "always on", a.fa, allr)
        for st in order:
            k = kpi(total(store["A1"], sc, st, a.fa, allr), on)
            e = "0" if st == "one gNB" else f"{k['energy']:.1f}"
            fw = "–" if st in ("one gNB", "always on") else f"{k['false_w']:.0f}"
            aw = "–" if st in ("one gNB", "always on") else f"{k['wakes']:.0f}"
            print(f"| {g} | {names[st]} | {k['int_h']:.1f} | {k['long_h']:.1f} | {k['dur']:.0f} | {k['viol']:.3f} | {e} | {fw} | {aw} |")
    print("\n## A. other configurations and wake-up times, all scenes (violated windows % / energy % of always on)\n")
    print("| configuration | wake-up ms | " + " | ".join(names[s] for s in order[1:]) + " |\n|" + "---|" * 7)
    for c in store:
        on = total(store[c], W.SCENES, "always on", a.fa, allr)
        ks = [kpi(total(store[c], W.SCENES, s, a.fa, allr), on) for s in order[1:]]
        w = W.CONF[c]["wake"] if c in W.CONF else c[1:]
        print(f"| {c} | {w} | " + " | ".join(f"{k['viol']:.3f} / {k['energy']:.0f}" for k in ks) + " |")
    print(f"\n## B. robot warning, {a.fa:g} FA/robot-min (model horizon 200 ms)\n")
    print("| scenes | outages | method | warned >= 50 / 100 / 200 ms % | with the measured drop too, >= 100 ms % | slowdowns wasted /robot-min | time lost s/robot-min (1 / 1.5 / 2 m/s) | with 2 s minimum stop |\n|" + "---|" * 8)
    for g, sc in rows.items():
        for st in ("rule", "model"):
            k = kpi(total(store["A1"], sc, st, a.fa, allr))
            print(f"| {g} | {k['ev']:.0f} | {st} | {k['w50']:.0f} / {k['w100']:.0f} / {k['w200']:.0f} | {k['wu']:.0f} | {k['fa']:.2f} | "
                  f"{k['t_v1']:.2f} / {k['t_false']:.2f} / {k['t_v2']:.2f} | {k['t_min2']:.2f} |")
    print("\n## B. by false-alarm rate: outages warned >= 100 ms %, rule / predictor\n")
    print("| scenes | " + " | ".join(f"{f:g} FA" for f in W.BUDGETS) + " |\n|" + "---|" * (len(W.BUDGETS) + 1))
    for g, sc in rows.items():
        print(f"| {g} | " + " | ".join(" / ".join(f"{kpi(total(store['A1'], sc, st, f, allr))['w100']:.0f}" for st in ("rule", "model")) for f in W.BUDGETS) + " |")
    print("\n## A. by false-alarm rate, all scenes: violated windows %, rule / predictor\n")
    print(" | ".join(f"{f:g} FA: " + " / ".join(f"{kpi(total(store['A1'], W.SCENES, st, f, allr))['viol']:.3f}" for st in ("rule", "model")) for f in W.BUDGETS))
    print("\n## Differences, 95 % bootstrap over runs\n")
    for g, sc in GROUPS.items():
        for x, y, key, lab in (("model", "rule", "viol", "A violated windows, pp"), ("model", "reactive", "viol", "A violated windows, pp"),
                               ("oracle", "reactive", "viol", "A violated windows, pp"), ("model", "rule", "w100", "B warned >= 100 ms, pp"),
                               ("model", "rule", "t_false", "B time lost, s/robot-min")):
            m, lo, hi = boot(store["A1"], sc, x, y, a.fa, key, a.boot)
            print(f"- {g}: {lab}, {x} - {y}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\n## Win rule (9.1)")
    for uc, key, sgn in (("A", "viol", -1), ("B", "w100", 1)):
        _, lo, hi = boot(store["A1"], W.SCENES, "model", "rule", a.fa, key, a.boot)
        sig = (lo > 0) if sgn > 0 else (hi < 0)
        d = [kpi(total(store["A1"], [s], "model", a.fa, allr))[key] - kpi(total(store["A1"], [s], "rule", a.fa, allr))[key] for s in W.HELD_OUT]
        print(f"{uc}: interval excludes 0 in favour: {sig}; per held-out scene {dict(zip(W.HELD_OUT, np.round(d, 3)))} -> WINS: {bool(sig and all(sgn * v > 0 for v in d))}")


if __name__ == "__main__":
    main()
