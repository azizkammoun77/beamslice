#!/usr/bin/env python3
"""Pre-flight figures, one per scene: SNR / SNR-drop label / LOS-lost over time for the
two +y UEs with the most SNR-drop steps, and a top view of the UE / blocker trajectories
over the scene's height map.

    python beam/plot_preflight.py RUN.h5 [RUN.h5 ...]   -> beam/figures/preflight_<scene>.png
"""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data"))
from dataset import load_run, snr_drop_blockage  # noqa: E402


def height_map(scene_name, xr, yr, res):
    import mitsuba as mi
    import sionna.rt as rt
    scene = rt.load_scene(getattr(rt.scene, scene_name))
    xs, ys = np.arange(*xr, res), np.arange(*yr, res)
    X, Y = np.meshgrid(xs, ys)
    o = mi.Point3f(X.ravel().astype(np.float32), Y.ravel().astype(np.float32),
                   np.full(X.size, 1000.0, np.float32))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o=o, d=mi.Vector3f(0, 0, -1)))
    z = np.where(np.array(si.is_valid()), np.array(si.p.z), np.nan).reshape(X.shape)
    return xs, ys, z


def plot(path, out_dir):
    d = load_run(path)
    meta, attrs = d["meta"], d["attrs"]
    scene = str(meta["scene"])
    dt = float(meta["dt_ms"])
    t = d["time_s"]
    lab = snr_drop_blockage(d["snr_db"], dt)
    P, B, tx = d["positions"], d["bus_pos"], np.asarray(meta["tx_pos"])
    plus = [u for u in range(P.shape[1]) if P[0, u, 1] > 0]
    ues = sorted(plus, key=lambda u: -int(lab[:, u].sum()))[:2]

    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.4])
    for k, u in enumerate(ues):
        ax = fig.add_subplot(gs[k])
        ax.plot(t, d["snr_db"][:, u], lw=1, color="k", label="best-beam SNR")
        ylo, yhi = ax.get_ylim()
        ax.fill_between(t, ylo, yhi, where=d["los_blocked"][:, u] > 0, step="mid",
                        color="tab:orange", alpha=0.25, lw=0, label="LOS lost (geometric)")
        ax.fill_between(t, ylo, yhi, where=lab[:, u] > 0, step="mid",
                        color="tab:red", alpha=0.45, lw=0, label="SNR-drop label")
        ax.set_ylim(ylo, yhi)
        ax.set_ylabel("SNR (dB)")
        ax.set_title(f"ue{u} (y = {P[0, u, 1]:+.1f} m): SNR-drop {100 * lab[:, u].mean():.1f}%"
                     f", LOS lost {100 * d['los_blocked'][:, u].mean():.1f}% of steps",
                     fontsize=10)
        if k == 0:
            ax.legend(loc="lower left", fontsize=8, ncol=3)
    fig.axes[-1].set_xlabel("time (s)")

    ax = fig.add_subplot(gs[2])
    allx = np.concatenate([P[..., 0].ravel(), B[..., 0].ravel(), [tx[0]]])
    xr = (allx.min() - 20, allx.max() + 20)
    yr = (-30, 30)
    xs, ys, z = height_map(scene, xr, yr, 0.5)
    im = ax.imshow(z, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap="Greys",
                   vmin=0, vmax=max(5.0, np.nanmax(z)), aspect="equal")
    plt.colorbar(im, ax=ax, fraction=0.02, label="obstacle height (m)")
    for u in range(P.shape[1]):
        c = "tab:blue" if P[0, u, 1] > 0 else "tab:green"
        ax.plot(P[:, u, 0], P[:, u, 1], color=c, lw=2)
        ax.plot(P[0, u, 0], P[0, u, 1], "o", color=c, ms=3)
    kinds = attrs["blocker_kind"]
    for j in range(B.shape[1]):
        L, W = (10.0, 2.6) if str(kinds[j]) == "truck" else (12.0, 2.5)
        ax.plot(B[:, j, 0], B[:, j, 1], color="tab:red", lw=0.8, alpha=0.6)
        ax.add_patch(Rectangle((B[0, j, 0] - L / 2, B[0, j, 1] - W / 2), L, W, fc="none",
                               ec="tab:red", lw=1))
    ax.plot(tx[0], tx[1], "*", color="gold", mec="k", ms=14)
    ax.set_xlim(*xr)
    ax.set_ylim(*yr)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"top view: +y UEs (blue), -y UEs (green), blockers at t=0 (red boxes) and "
                 f"their paths, gNB (star) - {t[-1] + dt / 1000:.0f} s", fontsize=10)
    fig.suptitle(f"{scene} - seed {attrs['seed']}, {attrs['n_ue']} UEs, "
                 f"{attrs['n_bus']} bus + {attrs['n_truck']} truck")
    fig.tight_layout()
    out = os.path.join(out_dir, f"preflight_{scene}.png")
    fig.savefig(out, dpi=90)
    print("wrote", out)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        plot(p, os.path.join(HERE, "figures"))
