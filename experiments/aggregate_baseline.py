#!/usr/bin/env python3
"""Aggregate the multi-seed BeamSlice baseline into per-slice mean +/- std.

Reads the per-seed KPI CSVs written by beamslice-baseline (one per --RngRun) and
reports, per slice, the mean +/- standard deviation across seeds of:
  * throughput (Mb/s)      - mean of the per-window aggregate throughput
  * p99 delay (ms)         - mean of the per-window p99 one-way delay
  * loss (%)               - mean of the per-window loss
  * SLA violation rate (%) - fraction of windows whose slice SLA was violated

Each per-seed value is computed over the windows where the slice had traffic, so
an idle warm-up window does not skew the statistics. A figure with per-slice bars
(error bars = std across seeds) for throughput, p99 delay and violation rate is
also saved.

Usage:
    python experiments/aggregate_baseline.py --dir experiments/results/baseline
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SLICES = ["URLLC", "eMBB", "mMTC"]
# SLA reference lines for the figure (per-window quantities).
SLA_P99_MS = {"URLLC": 5.0, "mMTC": 100.0}  # eMBB SLA is a throughput, not a delay


def per_seed_table(csv_path: str) -> pd.DataFrame:
    """One row per slice for a single seed."""
    df = pd.read_csv(csv_path)
    df = df[df.had_traffic == 1]
    rows = []
    for sl in SLICES:
        s = df[df.slice == sl]
        if len(s) == 0:
            continue
        rows.append(
            dict(
                slice=sl,
                throughput_mbps=s.throughput_mbps.mean(),
                p99_delay_ms=s.p99_delay_ms.mean(),
                loss_pct=s.loss_pct.mean(),
                violation_rate_pct=100.0 * s.sla_violation.mean(),
            )
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/results/baseline",
                    help="Directory with per-seed kpis_seed*.csv")
    ap.add_argument("--out", default=None, help="Figure path (PNG)")
    args = ap.parse_args()

    csvs = sorted(glob.glob(os.path.join(args.dir, "kpis_seed*.csv")))
    if not csvs:
        raise SystemExit(f"No kpis_seed*.csv found in {args.dir}")

    per_seed = pd.concat([per_seed_table(c).assign(seed=os.path.basename(c)) for c in csvs],
                         ignore_index=True)
    n_seeds = per_seed.seed.nunique()

    metrics = ["throughput_mbps", "p99_delay_ms", "loss_pct", "violation_rate_pct"]
    agg = per_seed.groupby("slice")[metrics].agg(["mean", "std"]).reindex(SLICES)

    # --- write the mean/std summary as a flat CSV (for versioning as a reference) ---
    summary_csv = os.path.join(args.dir, "baseline_summary.csv")
    flat = agg.copy()
    flat.columns = [f"{m}_{stat}" for m, stat in flat.columns]
    flat.insert(0, "n_seeds", n_seeds)
    flat.to_csv(summary_csv)
    print(f"Summary CSV written to: {summary_csv}")

    # --- print table ---
    print(f"BeamSlice baseline over {n_seeds} seeds (mean +/- std across seeds)\n")
    hdr = f"{'slice':6s} {'throughput(Mb/s)':>18s} {'p99 delay(ms)':>16s} {'loss(%)':>12s} {'SLA viol.(%)':>16s}"
    print(hdr)
    print("-" * len(hdr))
    for sl in SLICES:
        if sl not in agg.index or pd.isna(agg.loc[sl, ("throughput_mbps", "mean")]):
            continue
        def ms(m):
            return agg.loc[sl, (m, "mean")], agg.loc[sl, (m, "std")]
        tp = ms("throughput_mbps"); d = ms("p99_delay_ms"); l = ms("loss_pct"); v = ms("violation_rate_pct")
        print(f"{sl:6s} {tp[0]:9.2f} +/-{tp[1]:5.2f} {d[0]:8.2f} +/-{d[1]:5.2f} "
              f"{l[0]:5.3f} +/-{l[1]:5.3f} {v[0]:8.1f} +/-{v[1]:5.1f}")

    # --- figure: three panels (throughput, p99 delay, violation rate) ---
    out = args.out or os.path.join(args.dir, "baseline_summary.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    x = np.arange(len(SLICES))
    colors = ["tab:blue", "tab:green", "tab:orange"]

    panels = [
        ("throughput_mbps", "throughput (Mb/s)", None),
        ("p99_delay_ms", "mean per-window p99 delay (ms)", SLA_P99_MS),
        ("violation_rate_pct", "SLA violation rate (%)", None),
    ]
    for ax, (metric, label, sla) in zip(axes, panels):
        means = [agg.loc[sl, (metric, "mean")] if sl in agg.index else np.nan for sl in SLICES]
        stds = [agg.loc[sl, (metric, "std")] if sl in agg.index else np.nan for sl in SLICES]
        ax.bar(x, means, yerr=stds, capsize=5, color=colors, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(SLICES)
        ax.set_ylabel(label)
        ax.grid(True, axis="y", alpha=0.3)
        if sla:
            for i, sl in enumerate(SLICES):
                if sl in sla:
                    ax.plot([i - 0.4, i + 0.4], [sla[sl]] * 2, "r--", lw=1)
            ax.plot([], [], "r--", lw=1, label="SLA threshold")
            ax.legend(fontsize=8)

    fig.suptitle(f"BeamSlice baseline — per-slice KPIs, mean +/- std over {n_seeds} seeds "
                 f"(3 s each)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=130)
    print(f"\nFigure written to: {out}")


if __name__ == "__main__":
    main()
