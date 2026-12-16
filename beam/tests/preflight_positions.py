#!/usr/bin/env python3
"""Pre-flight: are all UEs / blockers / the gNB on free ground in every scene?

For every (split, scene, seed) of the Colab plan, at the full run duration, the exact
trajectories of the generator (generate_dataset.simulate_mobility) are checked. Checks
run in the local street frame (x along the street, y across; `street_frame` in the
config) and every probe point is mapped into the scene (generate_dataset.to_scene):
  * inside the scene's x/y bounding box,
  * on free ground: a top-down ray finds nothing above z = 0.05 m
      - UE: a 0.6 m x 0.6 m footprint around the UE,
      - blocker: its full length x width footprint (0.1 m grid),
      - gNB: its pole position (x, y),
  * every far-side UE (other side of the centre line from the gNB: +y for the built-in
    scenes, either side for mirrored procedural ones) has a blocker lane between it and
    the gNB and the LOS ray crosses that lane below the bus height, so a bus can block it.

Run:  ~/venvs/sionna/bin/python beam/tests/preflight_positions.py [--duration 60]
                [--splits val_shift,test_etoile_final]
Procedural scenes (gen_*, train_gen / val_gen) are built from their scene seed first.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
sys.path.insert(0, os.path.join(HERE, "..", "colab"))
import generate_dataset as gen  # noqa: E402
import run_plan  # noqa: E402

GROUND_EPS = 0.05   # m: anything higher than this is an obstacle
RES = 0.1           # m: x-grid of the free-ground profiles
UE_HALF = 0.3       # m: UE footprint half-size


def free_profile(scene, xs, y_lo, y_hi, cfg):
    """free[i] = True iff the local strip [xs[i]-RES/2, xs[i]+RES/2] x [y_lo, y_hi] is ground."""
    import mitsuba as mi
    ys = np.arange(y_lo, y_hi + 1e-9, RES)
    X, Y = np.meshgrid(xs, ys)
    P = gen.to_scene(cfg, np.stack([X, Y, np.zeros_like(X)], -1))
    o = mi.Point3f(P[..., 0].ravel().astype(np.float32), P[..., 1].ravel().astype(np.float32),
                   np.full(X.size, 1000.0, np.float32))
    si = scene.mi_scene.ray_intersect(mi.Ray3f(o=o, d=mi.Vector3f(0, 0, -1)))
    z = np.where(np.array(si.is_valid()), np.array(si.p.z), np.inf).reshape(X.shape)
    return (z <= GROUND_EPS).all(axis=0)   # no hit (off the ground plane) -> not free


def interval_free(free, xs, lo, hi):
    """All profile cells covering [lo, hi] are free (vectorised over lo/hi arrays)."""
    cum = np.concatenate([[0], np.cumsum(~free)])
    i0 = np.clip(np.searchsorted(xs, lo - RES / 2), 0, len(xs))
    i1 = np.clip(np.searchsorted(xs, hi + RES / 2), 0, len(xs))
    inside = (lo - RES / 2 >= xs[0]) & (hi + RES / 2 <= xs[-1])
    return inside & (cum[i1] - cum[i0] == 0)


def in_bbox(cfg, x, y, bmin, bmax):
    """Local points (x, y arrays) inside the scene's x/y bounding box."""
    P = gen.to_scene(cfg, np.stack([x, np.broadcast_to(y, np.shape(x)), np.zeros(np.shape(x))], -1))
    return ((P[..., 0] >= bmin[0]) & (P[..., 0] <= bmax[0]) &
            (P[..., 1] >= bmin[1]) & (P[..., 1] <= bmax[1]))


def check_scene(scene_name, runs, duration):
    import sionna.rt as rt
    scene = rt.load_scene(gen.scene_file(rt, scene_name))
    bb = scene.mi_scene.bbox()
    bmin, bmax = np.array(bb.min), np.array(bb.max)
    cfg0 = gen.load_config(run_plan.CONFIG, dict(run_plan.SETTINGS, scene=scene_name))
    if gen.street_frame(cfg0)[1] == 0.0 and not gen.street_frame(cfg0)[0].any():
        xs = np.arange(bmin[0], bmax[0], RES)          # identity frame: the whole scene
    else:                                              # local frame: the placement ranges
        lo = min(cfg0["ue_x_range"][0], cfg0["bus_x_range"][0]) - 20
        hi = max(cfg0["ue_x_range"][1], cfg0["bus_x_range"][1]) + 20
        xs = np.arange(lo, hi, RES)
    cache, res = {}, dict(bounds=0, ue_ground=0, blk_ground=0, gnb=0, lane=0, ue_steps=0,
                          plus_ue_steps=0, blk_steps=0)
    for split, seed in runs:
        cfg = gen.load_config(run_plan.CONFIG, dict(run_plan.SETTINGS, scene=scene_name,
                                                    seed=seed, duration_s=duration))
        ues, blockers, P, B = gen.simulate_mobility(cfg)
        tx = np.array(cfg["tx_pos"], dtype=float)
        # gNB pole on free ground, inside bounds
        key = ("gnb", round(tx[1] - UE_HALF, 2), round(tx[1] + UE_HALF, 2))
        cache.setdefault(key, free_profile(scene, xs, *key[1:], cfg))
        res["gnb"] += int(not interval_free(cache[key], xs, tx[0] - UE_HALF, tx[0] + UE_HALF))
        # UEs: fixed y per UE (no lateral motion), so check a per-y free profile along x
        for i in range(P.shape[1]):
            y = P[:, i, 1]
            assert np.ptp(y) == 0, "UE y changes over time; profile check assumes fixed y"
            y0, x = y[0], P[:, i, 0]
            key = ("ue", round(y0 - UE_HALF, 2), round(y0 + UE_HALF, 2))
            cache.setdefault(key, free_profile(scene, xs, *key[1:], cfg))
            ok_g = interval_free(cache[key], xs, x - UE_HALF, x + UE_HALF)
            ok_b = in_bbox(cfg, x, y0, bmin, bmax)
            res["ue_ground"] += int((~ok_g).sum())
            res["bounds"] += int((~ok_b).sum())
            res["ue_steps"] += len(x)
            if y0 * tx[1] < 0:                  # far side of the centre line from the gNB
                lanes = {b["pos"][1] for b in blockers}
                h_min = min(b["dims"][2] for b in blockers)
                # LOS ray height where it crosses a lane strictly between gNB and UE
                good = [ly for ly in lanes if min(tx[1], y0) < ly < max(tx[1], y0) and
                        tx[2] + (cfg["ue_height"] - tx[2]) * (ly - tx[1]) / (y0 - tx[1]) < h_min]
                res["plus_ue_steps"] += len(x)
                res["lane"] += 0 if good else len(x)
        # blockers: full footprint along their lane
        for j, b in enumerate(blockers):
            L, Wd = b["dims"][0], b["dims"][1]
            y0, x = B[0, j, 1], B[:, j, 0]
            key = ("blk", round(y0 - Wd / 2, 2), round(y0 + Wd / 2, 2))
            cache.setdefault(key, free_profile(scene, xs, *key[1:], cfg))
            ok = interval_free(cache[key], xs, x - L / 2, x + L / 2)
            for cx, cy in ((-L / 2, -Wd / 2), (-L / 2, Wd / 2), (L / 2, -Wd / 2), (L / 2, Wd / 2)):
                ok &= in_bbox(cfg, x + cx, y0 + cy, bmin, bmax)
            res["blk_ground"] += int((~ok).sum())
            res["blk_steps"] += len(x)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration", type=float, default=run_plan.DURATION)
    ap.add_argument("--splits", help="comma-separated split names (default: the whole plan)")
    args = ap.parse_args()
    by_scene = {}
    for split, scene, seeds in run_plan.select_plan(args.splits and args.splits.split(",")):
        for s in seeds:
            by_scene.setdefault(run_plan.scene_of(scene, s), []).append((split, s))
    all_ok = True
    print(f"settings {run_plan.SETTINGS}, {args.duration:.0f} s per run")
    for scene, runs in by_scene.items():
        r = check_scene(scene, runs, args.duration)
        ok = r["bounds"] == r["ue_ground"] == r["blk_ground"] == r["gnb"] == r["lane"] == 0
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {scene:32s} {len(runs)} runs | "
              f"UE out-of-bounds {r['bounds']}/{r['ue_steps']}, UE on obstacle "
              f"{r['ue_ground']}/{r['ue_steps']} | blocker on obstacle/out "
              f"{r['blk_ground']}/{r['blk_steps']} | gNB blocked {r['gnb']} | "
              f"far-side UE-steps without a lane {r['lane']}/{r['plus_ue_steps']}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
