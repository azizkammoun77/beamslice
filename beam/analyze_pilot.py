#!/usr/bin/env python3
"""Sanity checks + figures for a generated beam dataset (step 1.2.6).

Reads an HDF5 produced by beam/data/generate_dataset.py and, for the pilot:
  * plots the serving-beam SNR over time for one UE, with blockage periods shaded;
  * plots the serving-beam index over time (smooth while moving, jumps on blockage);
  * reports how often blockages happen and how long they last.

Usage (ray-tracing venv or ns3ml venv with h5py/matplotlib):
    python beam/analyze_pilot.py --h5 data/raw/beam/pilot_seed0.h5 --ue 0
"""
import argparse
import os

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def runs_of_ones(mask):
    """Start/stop indices of contiguous True runs in a 1-D boolean array."""
    m = np.asarray(mask).astype(int)
    d = np.diff(np.concatenate([[0], m, [0]]))
    starts = np.where(d == 1)[0]
    stops = np.where(d == -1)[0]
    return list(zip(starts, stops))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--ue", type=int, default=0, help="UE to plot in detail")
    ap.add_argument("--outdir", default="experiments/results/phase1")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    with h5py.File(args.h5, "r") as h:
        dt_ms = float(h.attrs["dt_ms"])
        g = h["run_000"]
        t = g["time_s"][:]
        snr = g["snr_db"][:]            # [T, U] serving SNR
        best = g["best_beam"][:]        # [T, U]
        blocked = g["los_blocked"][:]   # [T, U]
        cls = list(g.attrs["ue_class"])
        n_ue = snr.shape[1]

    # ---------- blockage statistics (all UEs) ----------
    print(f"dataset: {args.h5}  ({len(t)} steps, {n_ue} UEs, dt={dt_ms} ms)")
    print(f"overall blockage: {100*blocked.mean():.1f}% of UE-steps\n")
    print(f"{'UE':>3} {'class':>6} {'blocked%':>9} {'events':>7} {'mean_dur(ms)':>13} {'max_dur(ms)':>12}")
    all_durs = []
    for u in range(n_ue):
        rr = runs_of_ones(blocked[:, u] == 1)
        durs = [(stop - start) * dt_ms for start, stop in rr]
        all_durs += durs
        md = np.mean(durs) if durs else 0.0
        xd = np.max(durs) if durs else 0.0
        print(f"{u:>3} {cls[u]:>6} {100*blocked[:,u].mean():>8.1f}% {len(rr):>7} "
              f"{md:>13.0f} {xd:>12.0f}")
    if all_durs:
        print(f"\nblockage events: {len(all_durs)} total, "
              f"mean {np.mean(all_durs):.0f} ms, median {np.median(all_durs):.0f} ms, "
              f"max {np.max(all_durs):.0f} ms")

    # ---------- figure 1: serving SNR over time for one UE, blockage shaded ----------
    u = args.ue
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t, snr[:, u], lw=1.2, color="tab:blue")
    ax.set_xlabel("time (s)"); ax.set_ylabel("serving-beam SNR (dB)")
    ax.set_title(f"UE {u} ({cls[u]}) — serving-beam SNR, blockage shaded")
    for start, stop in runs_of_ones(blocked[:, u] == 1):
        ax.axvspan(t[start], t[min(stop, len(t)-1)], color="red", alpha=0.18)
    ax.grid(True, alpha=0.3)
    f1 = os.path.join(args.outdir, f"pilot_snr_ue{u}.png")
    fig.tight_layout(); fig.savefig(f1, dpi=130); plt.close(fig)

    # ---------- figure 2: serving-beam index over time for one UE ----------
    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.plot(t, best[:, u], lw=0.8, color="tab:green", marker=".", ms=2)
    ax.set_xlabel("time (s)"); ax.set_ylabel("serving-beam index (0..63)")
    ax.set_title(f"UE {u} ({cls[u]}) — serving-beam index (jumps during blockage)")
    for start, stop in runs_of_ones(blocked[:, u] == 1):
        ax.axvspan(t[start], t[min(stop, len(t)-1)], color="red", alpha=0.18)
    ax.grid(True, alpha=0.3)
    f2 = os.path.join(args.outdir, f"pilot_beam_ue{u}.png")
    fig.tight_layout(); fig.savefig(f2, dpi=130); plt.close(fig)

    # ---------- figure 3: all-UE overview (SNR + blockage heatmap) ----------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for uu in range(n_ue):
        a1.plot(t, snr[:, uu], lw=0.9, label=f"UE{uu} ({cls[uu]})")
    a1.set_ylabel("serving SNR (dB)"); a1.legend(fontsize=7, ncol=n_ue); a1.grid(True, alpha=0.3)
    a1.set_title("All UEs — serving-beam SNR and blockage")
    a2.imshow(blocked.T, aspect="auto", cmap="Reds", interpolation="nearest",
              extent=[t[0], t[-1], n_ue - 0.5, -0.5])
    a2.set_yticks(range(n_ue)); a2.set_yticklabels([f"UE{u}" for u in range(n_ue)])
    a2.set_xlabel("time (s)"); a2.set_ylabel("blocked")
    f3 = os.path.join(args.outdir, "pilot_overview.png")
    fig.tight_layout(); fig.savefig(f3, dpi=130); plt.close(fig)

    print(f"\nfigures: {f1}\n         {f2}\n         {f3}")


if __name__ == "__main__":
    main()
