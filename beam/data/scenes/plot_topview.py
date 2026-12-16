#!/usr/bin/env python3
"""Top-view figure of procedural scenes: buildings by material (height labelled), gNB,
lanes, sidewalks and UE paths. No ray tracing needed (geometry from the scene seed).

    python beam/data/scenes/plot_topview.py gen_1004 gen_1006 gen_1018 --out-dir beam/figures
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scenes import procedural as P  # noqa: E402

MAT_COLOR = {"concrete": "#257de0", "glass": "#f47230", "brick": "#00b894"}  # slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def plot(name, out_dir):
    p = P.sample_street(P.scene_seed(name))
    W, s, c, g = p["width"], p["sidewalk"], p["carriageway_half"], p["gnb"]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    # sidewalks
    for y0 in (W / 2 - s, -W / 2):
        ax.add_patch(Rectangle((-P.STREET_HALF, y0), 2 * P.STREET_HALF, s,
                               facecolor="#f2f2f2", edgecolor="none", zorder=0))
    # buildings (2 px surface gap = white edge)
    for b in p["buildings"]:
        lo, hi = P.building_box(b, W)
        ax.add_patch(Rectangle(lo[:2], *(hi - lo)[:2], facecolor=MAT_COLOR[b["mat"]],
                               edgecolor="white", linewidth=1.5, zorder=1))
        if hi[0] - lo[0] >= 9:
            ax.text((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, f"{b['h']:.0f} m",
                    ha="center", va="center", fontsize=8, color="white", zorder=2)
    # lanes (both directions), UE paths, gNB
    for ly, lab in ((p["bus_lane_y"], "bus lane"), (p["truck_lane_y"], "truck lane")):
        for sgn in (1, -1):
            ax.axhline(sgn * ly, color=INK2, lw=1, ls="--" if lab == "bus lane" else ":",
                       zorder=1)
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    for y in (p["sidewalk_y"], p["sidewalk_y_neg"]):
        ax.plot([-85, 85], [y, y], color=INK, lw=2, zorder=2, solid_capstyle="round")
    ax.plot(g["x"], g["y"], marker="*", ms=16, color=INK, mec="white", mew=1.5, zorder=3)
    ax.annotate(f"gNB {g['mount']}, h {g['z']:.1f} m", (g["x"], g["y"]),
                xytext=(8, 8 if g["y"] > 0 else -14), textcoords="offset points", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none"), zorder=4)
    ax.text(86, p["sidewalk_y"], " far-side UEs (6)", va="center", fontsize=9, color=INK)
    ax.text(86, p["sidewalk_y_neg"], " gNB-side UEs (2)", va="center", fontsize=9, color=INK)
    ax.set_xlim(-P.FLOOR_HALF_X, P.FLOOR_HALF_X)
    ax.set_ylim(-W / 2 - 32, W / 2 + 32)
    ax.set_aspect("equal")
    ax.set_xlabel("x along the street (m)", color=INK2)
    ax.set_ylabel("y across (m)", color=INK2)
    ax.tick_params(colors=INK2)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.set_title(f"{name}{' (mirrored: gNB on +y)' if p['mirrored'] else ''}: street {W:.1f} m (sidewalks {s:.1f} m, "
                 f"{p['n_lanes_per_dir']} lane(s)/dir), {len(p['cross_streets'])} cross "
                 f"streets, bus {p['bus']['len']:.1f}x{p['bus']['width']:.1f}x"
                 f"{p['bus']['height']:.1f} m", fontsize=11, color=INK, loc="left")
    handles = [Patch(color=MAT_COLOR[m], label=m) for m in P.MATERIALS] + [
        plt.Line2D([], [], color=INK2, ls="--", label="bus lanes (±y)"),
        plt.Line2D([], [], color=INK2, ls=":", label="truck lanes (±y)"),
        Patch(facecolor="#f2f2f2", label="sidewalk")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
              fontsize=9)
    fig.tight_layout()
    out = os.path.join(out_dir, f"procedural_{name}_topview.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out-dir", default="beam/figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for n in a.scenes:
        print(plot(n, a.out_dir))


if __name__ == "__main__":
    main()
