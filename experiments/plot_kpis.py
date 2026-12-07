#!/usr/bin/env python3
"""Plot BeamSlice per-slice KPIs over time from the baseline simulation CSV.

Reads the CSV produced by sim/beamslice-baseline/beamslice-baseline.cc and
saves one figure with, per slice, throughput and p99 delay over time, with the
relevant SLA thresholds drawn as dashed lines.

Usage:
    python experiments/plot_kpis.py --csv <path/to/kpis_*.csv> [--out figure.png]

The CSV columns are:
    window_start_s, window_end_s, slice, active_ues, throughput_mbps,
    mean_delay_ms, p99_delay_ms, loss_pct, ue_share_meeting_tput,
    sla_violation, had_traffic
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # headless (WSL / no display)
import matplotlib.pyplot as plt
import pandas as pd

# SLA thresholds, kept in sync with docs/scenario.md section 3 and the .cc file.
SLA = {
    "URLLC": {"p99_delay_ms": 5.0},       # p99 delay <= 5 ms (and loss <= 0.1 %)
    "eMBB": {"throughput_mbps": 20.0},    # per-UE throughput >= 20 Mb/s
    "mMTC": {"p99_delay_ms": 100.0},      # delivered within 100 ms (delivery >= 99 %)
}

SLICE_ORDER = ["URLLC", "eMBB", "mMTC"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to the KPI CSV")
    ap.add_argument("--out", default=None, help="Output figure path (PNG)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Use the window end time as the x coordinate.
    df["t"] = df["window_end_s"]

    slices = [s for s in SLICE_ORDER if s in df["slice"].unique()]
    n = len(slices)

    # One row per slice; left column = throughput, right column = p99 delay.
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.2 * n), squeeze=False)

    for row, sl in enumerate(slices):
        sub = df[df["slice"] == sl].sort_values("t")

        # --- throughput ---
        ax_t = axes[row][0]
        ax_t.plot(sub["t"], sub["throughput_mbps"], color="tab:blue", lw=1.5)
        ax_t.set_ylabel("throughput (Mb/s)")
        ax_t.set_title(f"{sl} — aggregate throughput")
        ax_t.grid(True, alpha=0.3)
        if sl == "eMBB":
            # eMBB SLA is per-UE; draw the aggregate equivalent (threshold * n_UEs
            # when known) is misleading, so annotate the per-UE line instead.
            n_ue = sub["active_ues"].replace(0, pd.NA).dropna()
            if not n_ue.empty:
                thr = SLA["eMBB"]["throughput_mbps"] * n_ue.mode().iloc[0]
                ax_t.axhline(thr, color="red", ls="--", lw=1,
                             label=f"{SLA['eMBB']['throughput_mbps']:.0f} Mb/s x {int(n_ue.mode().iloc[0])} UEs")
                ax_t.legend(loc="best", fontsize=8)

        # --- p99 delay ---
        ax_d = axes[row][1]
        ax_d.plot(sub["t"], sub["p99_delay_ms"], color="tab:green", lw=1.5)
        ax_d.set_ylabel("p99 delay (ms)")
        ax_d.set_title(f"{sl} — p99 one-way delay")
        ax_d.grid(True, alpha=0.3)
        if sl in SLA and "p99_delay_ms" in SLA[sl]:
            thr = SLA[sl]["p99_delay_ms"]
            ax_d.axhline(thr, color="red", ls="--", lw=1, label=f"SLA p99 = {thr:.0f} ms")
            ax_d.legend(loc="best", fontsize=8)

        # Shade windows flagged as SLA violations (on both panels).
        viol = sub[sub["sla_violation"] == 1]
        for ax in (ax_t, ax_d):
            for t in viol["t"]:
                ax.axvspan(t - 0.05, t, color="red", alpha=0.08)

    for ax_row in axes:
        for ax in ax_row:
            ax.set_xlabel("time (s)")

    fig.suptitle("BeamSlice baseline — per-slice KPIs over time\n"
                 "(red dashed = SLA threshold, red shading = violated windows)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out = args.out
    if out is None:
        base = os.path.splitext(args.csv)[0]
        out = base + ".png"
    fig.savefig(out, dpi=130)
    print(f"Figure written to: {out}")


if __name__ == "__main__":
    main()
