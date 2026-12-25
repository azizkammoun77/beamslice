#!/usr/bin/env python3
"""Why do (perfect) warnings help or not? Classify the URLLC violation windows of a run
(docs/phase2-design.md §7).

Per 100 ms window: the worst URLLC DL SINR in it (min over URLLC UEs of their per-TB SINR)
and whether any URLLC UE is blocked (trace label). Violation windows are split into
  deep fade  : min SINR < --deep-db (default -5 dB, below what the lowest MCS decodes):
               no scheduling, priority or MCS action can deliver the packets there;
  blocked    : a URLLC UE blocked but min SINR >= --deep-db (a robust MCS / more RBs could);
  clear      : no URLLC blockage (residual air losses, as the phase-0 baseline).

  python experiments/phase2/why_gonogo.py --dir experiments/results/phase2/gonogo --tag static_priority
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--tag", default="static_priority")
    ap.add_argument("--trace", default="experiments/phase2/traces/test_cars_r0r1.csv")
    ap.add_argument("--offset-ms", type=float, default=2000)
    ap.add_argument("--deep-db", type=float, default=-5.0)
    a = ap.parse_args()
    tr = pd.read_csv(a.trace)
    blk = tr[[f"drop{i}" for i in range(6)]].values.any(1)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.dir, f"kpis_{a.tag}_run*.csv"))):
        s = int(re.search(r"_run(\d+)\.csv", p).group(1))
        k = pd.read_csv(p)
        k = k[(k.slice == "URLLC") & (k.had_traffic == 1)]
        q = pd.read_csv(os.path.join(a.dir, f"sinr_{a.tag}_run{s}.csv"))
        q = q[q.slice == "URLLC"]
        for w in k.itertuples():
            t0, t1 = w.window_start_s * 1000, w.window_end_s * 1000
            x = q[(q.t_ms >= t0) & (q.t_ms < t1)].sinr_db
            mn = x.min() if len(x) else np.nan
            b = blk[int((t0 + a.offset_ms) // 10):int((t1 + a.offset_ms) // 10)].any()
            cls = "deep fade" if mn < a.deep_db else ("blocked" if b else "clear")
            rows.append(dict(seed=s, viol=w.sla_violation, cls=cls))
    df = pd.DataFrame(rows)
    tot = len(df)
    print(f"{a.tag}: {tot} URLLC windows, {df.viol.sum()} violations ({100 * df.viol.mean():.1f} %)")
    for c in ("deep fade", "blocked", "clear"):
        x = df[df.cls == c]
        print(f"  {c:9s}: {100 * len(x) / tot:5.1f} % of windows, violation rate "
              f"{100 * x.viol.mean() if len(x) else float('nan'):5.1f} %, "
              f"{100 * x.viol.sum() / max(df.viol.sum(), 1):5.1f} % of all violations")


if __name__ == "__main__":
    main()
