#!/usr/bin/env python3
"""Aggregate the phase-2 go/no-go runs (docs/phase2-design.md §4, §7).

Per controller (tag = <policy>_<lever>) and seed, from kpis_<tag>_run<k>.csv: per slice the
SLA violation rate (% of 100 ms windows with traffic), throughput and loss; URLLC violations
split by whether any URLLC UE is blocked in the window (trace label), the windows where a
warning can matter. Mean ± std over seeds, and the paired difference vs static (same seed).

  python experiments/phase2/aggregate_gonogo.py --dir experiments/results/phase2/gonogo
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

TAGS = ["static_priority", "reactive_priority", "oracle_priority", "oracle_mcs", "oracle_both"]
LABEL = {"static_priority": "static", "reactive_priority": "reactive (priority)",
         "oracle_priority": "oracle warnings, priority", "oracle_mcs": "oracle warnings, MCS -4",
         "oracle_both": "oracle warnings, priority + MCS -4"}


def blocked_windows(trace, offset_ms, starts):
    t = pd.read_csv(trace)
    d = t[[f"drop{i}" for i in range(6)]].values.any(1)
    out = []
    for s in starts:
        a, b = int((s * 1000 + offset_ms) // 10), int(((s + 0.1) * 1000 + offset_ms) // 10)
        out.append(bool(d[a:b].any()))
    return np.array(out)


def seed_row(path, trace, offset_ms):
    df = pd.read_csv(path)
    df = df[df.had_traffic == 1]
    r = {}
    for sl in ("URLLC", "eMBB", "mMTC"):
        x = df[df.slice == sl]
        r[f"{sl}_viol"] = 100 * x.sla_violation.mean()
        r[f"{sl}_tput"] = x.throughput_mbps.mean()
        r[f"{sl}_loss"] = x.loss_pct.mean()
    u = df[df.slice == "URLLC"]
    bw = blocked_windows(trace, offset_ms, u.window_start_s.values)
    r["URLLC_viol_blocked"] = 100 * u.sla_violation.values[bw].mean() if bw.any() else np.nan
    r["URLLC_viol_clear"] = 100 * u.sla_violation.values[~bw].mean() if (~bw).any() else np.nan
    r["blocked_windows_pct"] = 100 * bw.mean()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--trace", default="experiments/phase2/traces/test_cars_r0r1.csv")
    ap.add_argument("--offset-ms", type=float, default=2000)
    a = ap.parse_args()
    rows = []
    for tag in TAGS:
        for p in sorted(glob.glob(os.path.join(a.dir, f"kpis_{tag}_run*.csv"))):
            s = int(re.search(r"_run(\d+)\.csv", p).group(1))
            rows.append(dict(tag=tag, seed=s, **seed_row(p, a.trace, a.offset_ms)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.dir, "gonogo_per_seed.csv"), index=False)
    keys = ["URLLC_viol", "URLLC_viol_blocked", "URLLC_viol_clear", "URLLC_loss", "eMBB_viol",
            "eMBB_tput", "mMTC_viol"]
    print("| controller | seeds | URLLC viol. % | in blocked windows | in clear windows | URLLC loss % "
          "| eMBB viol. % | eMBB Mb/s | mMTC viol. % |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag in TAGS:
        x = df[df.tag == tag]
        if x.empty:
            continue
        print(f"| {LABEL[tag]} | {len(x)} | " + " | ".join(
            f"{x[k].mean():.1f} ± {x[k].std(ddof=0):.1f}" for k in keys) + " |")
    st = df[df.tag == "static_priority"].set_index("seed")
    print("\nPaired difference vs static (same seed), mean ± std:\n")
    print("| controller | Δ URLLC viol. pp | Δ in blocked windows | Δ eMBB viol. pp | Δ eMBB Mb/s | Δ mMTC viol. pp |")
    print("|---|---|---|---|---|---|")
    for tag in TAGS[1:]:
        x = df[df.tag == tag].set_index("seed")
        com = x.index.intersection(st.index)
        if len(com) == 0:
            continue
        d = {k: (x.loc[com, k] - st.loc[com, k]) for k in ("URLLC_viol", "URLLC_viol_blocked",
                                                            "eMBB_viol", "eMBB_tput", "mMTC_viol")}
        print(f"| {LABEL[tag]} | " + " | ".join(f"{v.mean():+.1f} ± {v.std(ddof=0):.1f}" for v in d.values()) + " |")
    print(f"\nblocked URLLC windows: {df.blocked_windows_pct.mean():.0f} % of windows")


if __name__ == "__main__":
    main()
