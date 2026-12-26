#!/usr/bin/env python3
"""Aggregate two-gNB runs (run_2gnb.sh) into one table: mean ± std over seeds of the SLA
violation rates (URLLC / eMBB / mMTC), the URLLC violation windows caused by a switch (false
alarm / true alarm), switches per UE-minute, warned share, and PRB use per gNB (URLLC share
of each carrier, % of its PRB-slots), plus the paired URLLC difference vs single.

  python experiments/phase2/aggregate_2gnb.py experiments/results/phase2/2gnb/stage1
"""
import argparse
import glob
import json
import os
import re

import numpy as np

ORDER = ["single", "static", "ho", "dcswitch", "dupsel", "dupall"]
TRIG = {"oracle": 1, "reactive": 0, "predictor": 2}


def parse(path):
    t = open(path).read()
    r = {}
    for sl in ("URLLC", "eMBB", "mMTC"):
        m = re.search(rf"^\s*{sl} \|.*?\|\s*([\d.]+) %\s+\((\d+)/(\d+) windows\)", t, re.M)
        r[f"{sl}_viol"] = float(m.group(1)) if m else np.nan
        m2 = re.search(rf"^\s*{sl} \|\s*([\d.]+) \|", t, re.M)
        r[f"{sl}_tput"] = float(m2.group(1)) if m2 else np.nan
    m = re.search(r"warned share of URLLC UE-steps=([\d.e+-]+)", t)
    r["warned_pct"] = float(m.group(1)) if m else np.nan
    m = re.search(r"SWITCH (.*)", t)
    if m:
        for k, v in re.findall(r"(\w+)=([\d.e+-]+)", m.group(1)):
            r[k] = float(v)
    for g in (1, 2):
        m = re.search(rf"PRB gnb{g} rb=\d+ URLLC_pct=([\d.e+-]+) eMBB_pct=([\d.e+-]+) mMTC_pct=([\d.e+-]+)", t)
        if m:
            r[f"prb{g}_urllc"], r[f"prb{g}_embb"], r[f"prb{g}_mmtc"] = map(float, m.groups())
    r["windows"] = int(re.search(r"URLLC \|.*\((\d+)/(\d+) windows\)", t).group(2))
    return r


SAT_SLOTS = 700   # of 800 slots per window: eMBB (a blocked user's full queue) takes the cell


def saturated(path):
    """URLLC violations (% of all windows) inside / outside the windows where eMBB grants fill
    gNB 1's slots (docs/phase2-design.md §8.3: load-based beam allocation starves the robots)."""
    import pandas as pd
    d = pd.read_csv(path)
    u = d[(d.slice == "URLLC") & (d.had_traffic == 1)].set_index("window_start_s")
    e = d[d.slice == "eMBB"].set_index("window_start_s").reindex(u.index)
    sat, v = (e.slots_used > SAT_SLOTS).values, (u.sla_violation == 1).values
    # Window-edge artefact of the metric: packets in flight at the edge count as lost although
    # they arrive (in time) in the next window. Edge-corrected: a window violated by loss only is
    # dropped if its deficit is fully received within the next two windows, all with p99 <= 5 ms.
    rx, p99 = u.throughput_mbps.values / 0.016, u.p99_delay_ms.values        # 200 B per 100 ms
    ve = v.copy()
    for i in np.flatnonzero(v):
        nxt = slice(i + 1, i + 3)
        deficit, back = 300 - rx[i], (rx[nxt] - 300).sum()                   # 6 UEs x 50 packets
        if p99[i] <= 5 and len(rx[nxt]) and (p99[nxt] <= 5).all() and round(back) >= round(deficit):
            ve[i] = False
    return dict(viol_edge=100 * np.mean(ve), viol_edge_clear=100 * np.mean(ve & ~sat), viol_sat=100 * np.mean(v & sat), viol_clear=100 * np.mean(v & ~sat), sat_pct=100 * np.mean(sat))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--single-dir", default=None, help="where the single-gNB runs are (paired diff)")
    a = ap.parse_args()
    runs = {}
    for d in a.dirs:
        for p in glob.glob(os.path.join(d, "log_*_run*.txt")):
            m = re.match(r"log_(.+)_run(\d+)\.txt", os.path.basename(p))
            if "KPI CSV" not in open(p).read():
                continue
            r = parse(p)
            r.update(saturated(p.replace("log_", "kpis_").replace(".txt", ".csv")))
            runs.setdefault(m.group(1), {})[int(m.group(2))] = r
    sd = a.single_dir or a.dirs[0]
    single = {}
    for p in glob.glob(os.path.join(sd, "log_single_*_run*.txt")):
        s = int(re.search(r"_run(\d+)", p).group(1))
        single[s] = parse(p)["URLLC_viol"]

    def key(tag):
        st, tr = tag.split("_")[:2]
        return (ORDER.index(st) if st in ORDER else 9, TRIG.get(tr, 9), tag)

    def ms(v):
        v = np.array(v, float)
        return f"{np.nanmean(v):.1f} ± {np.nanstd(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"

    print("| strategy | trigger | seeds | URLLC viol. % | edge-corrected | of which eMBB saturates gNB 1 | other windows | Δ vs single (pp) | by false-alarm switch % | "
          "by true switch % | switches /UE-min (false share) | warned % | eMBB viol. % | mMTC viol. % | "
          "PRB gNB 1 URLLC % | PRB gNB 2 URLLC % |")
    print("|" + "---|" * 16)
    out = {}
    for tag in sorted(runs, key=key):
        R = runs[tag]
        seeds = sorted(R)
        st, tr = tag.split("_")[:2]
        trig = "–" if st in ("single", "static", "dupall") else tr
        g = lambda k: [R[s].get(k, np.nan) for s in seeds]  # noqa: E731
        win = np.array(g("windows"), float)
        fa = 100 * np.array(g("viol_windows_caused_by_false_alarm_switch"), float) / win
        tru = 100 * np.array(g("viol_windows_caused_by_true_switch"), float) / win
        sw_t, sw_f = np.array(g("switches_true")), np.array(g("switches_false"))
        fshare = np.where(sw_t + sw_f > 0, sw_f / np.maximum(sw_t + sw_f, 1), np.nan)
        diff = [R[s]["URLLC_viol"] - single[s] for s in seeds if s in single]
        print(f"| {st} | {trig} | {len(seeds)} | {ms(g('URLLC_viol'))} | {ms(g('viol_edge'))} | {ms(g('viol_sat'))} | {ms(g('viol_clear'))} | {ms(diff) if diff else '–'} | "
              f"{ms(fa)} | {ms(tru)} | {np.nanmean(g('per_UE_min')):.1f}{f' ({np.nanmean(fshare) * 100:.0f} %)' if np.isfinite(fshare).any() else ''} | "
              f"{ms(g('warned_pct'))} | {ms(g('eMBB_viol'))} | {ms(g('mMTC_viol'))} | "
              f"{ms(g('prb1_urllc'))} | {ms(g('prb2_urllc'))} |")
        out[tag] = {s: R[s] for s in seeds}
    json.dump(out, open(os.path.join(a.dirs[0], "summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
