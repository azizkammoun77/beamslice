#!/usr/bin/env python3
"""Second-gNB feasibility (docs/phase2-design.md §8): is a second gNB usable while the
serving gNB is blocked?

For held-out runs (default test_cars runs 0 and 1: the runs replayed in ns-3; never a
training split, never test_etoile_final) the run's exact mobility is rebuilt from its seed
(checked against the stored positions) and Sionna RT traces, at every `--every`-th step,
the stored gNB (gNB 1, re-traced as a check against the stored SNR) plus candidate gNB-2
positions, all as transmitters of one solve. Same codebook, power, noise and solver
settings as the dataset generator.

  trace:   ~/venvs/sionna/bin/python experiments/phase2/second_gnb.py trace --run 0
  analyse: ~/venvs/ns3ml/bin/python experiments/phase2/second_gnb.py analyse --runs 0 1

Analysis, per UE-step with gNB 1 blocked (the phase-1 drop label on gNB 1's stored full-rate
best-beam SNR, i.e. >= 10 dB under its pre-drop reference R1):
  usable    gNB 2's best-beam SNR >= R1 - 10 dB  (gNB 2 is not itself "in a drop"
            relative to gNB 1's normal level; in ns-3 trace terms: attenuation <= 10 dB)
  strong    gNB 2's best-beam SNR >= R1 - 3 dB
  better    gNB 2's best-beam SNR >= gNB 1's SNR + 10 dB (switching gains >= 10 dB)
plus the joint outage (both below R1 - 10 dB) as a share of all UE-steps.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "beam", "data"))
sys.path.insert(0, os.path.join(REPO, "beam", "colab"))
OUT = os.path.join(REPO, "experiments", "results", "phase2", "second_gnb")

# candidate gNB-2 positions in the street frame of simple_street_canyon(_with_cars);
# gNB 1 is the dataset's tx_pos [0, -8, 10] (facade-mounted on the -y side)
POSITIONS = {
    "opp_x0":   [0.0, 8.0, 10.0],     # opposite facade, same x
    "opp_x50":  [50.0, 8.0, 10.0],    # opposite facade, 50 m along the street
    "same_x60": [60.0, -8.0, 10.0],   # same facade, 60 m along the street
}
SPLITS_OK = ("test_cars", "test_seen")   # held-out, canyon geometry of the positions above


def run_cfg(split, run):
    import generate_dataset as gen
    import h5py
    import run_plan
    path = os.path.join(REPO, "data", "raw", "beam", "full", f"{split}.h5")
    with h5py.File(path, "r") as f:
        key = sorted(f.keys())[run]
        g = f[key]
        seed = int(g.attrs["seed"])
        stored = dict(positions=g["positions"][:], snr=g["snr_db"][:],
                      ue_class=[str(c) for c in g.attrs["ue_class"]])
        scene = str(f.attrs["scene"])
        tx1 = np.asarray(f.attrs["tx_pos"], dtype=np.float64)
    cfg = gen.load_config(run_plan.CONFIG, dict(scene=scene, seed=seed,
                                                duration_s=run_plan.DURATION, **run_plan.SETTINGS))
    return cfg, seed, stored, tx1


def free_ground(scene, xy, mi):
    """Height of the first surface under (x, y), from a ray cast down from 200 m."""
    ray = mi.Ray3f(o=mi.Point3f(float(xy[0]), float(xy[1]), 200.0), d=mi.Vector3f(0, 0, -1))
    si = scene.mi_scene.ray_intersect(ray)
    return float(200.0 - si.t[0]) if bool(si.is_valid()[0]) else float("nan")


def trace(a):
    import generate_dataset as gen
    assert a.split in SPLITS_OK, a.split
    cfg, seed, stored, tx1 = run_cfg(a.split, a.run)
    variant = gen.pick_variant(a.variant)
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt import PathSolver, PlanarArray, Receiver, SceneObject, Transmitter, load_scene

    ues, blockers, ue_traj, blk_traj = gen.simulate_mobility(cfg)
    dev = np.abs(ue_traj - stored["positions"]).max()
    assert dev < 1e-3, f"mobility does not reproduce the stored run (max {dev:.3g} m)"
    assert gen.street_frame(cfg)[1] == 0.0 and not gen.street_frame(cfg)[0].any()

    scene = load_scene(gen.scene_file(rt, cfg["scene"]))
    scene.frequency = cfg["freq_hz"]
    scene.tx_array = PlanarArray(num_rows=cfg["n_el"], num_cols=cfg["n_az"], pattern="iso",
                                 polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
    keep = a.only or list(POSITIONS)
    names = ["gnb1"] + keep
    pos = [tx1.tolist()] + [POSITIONS[k] for k in keep]
    ground = {n: free_ground(scene, p[:2], mi) for n, p in zip(names, pos)}
    print("surface height under each gNB (0 = street level):", ground)
    for n, p in zip(names, pos):
        scene.add(Transmitter(n, p))
    for i, u in enumerate(ues):
        scene.add(Receiver(f"ue{i}", u["pos"].tolist()))
    objs = []
    for j, b in enumerate(blockers):
        o = SceneObject(mi_mesh=mi.load_dict({"type": "cube"}), name=f"blk{j}",
                        radio_material=scene.radio_materials[cfg["bus_material"]])
        o.scaling = (b["dims"] / 2.0).tolist()
        o.position = b["pos"].tolist()
        scene.edit(add=o)
        objs.append(o)

    W = gen.dft_codebook(cfg["n_az"], cfg["n_el"])
    solver = PathSolver()
    steps = np.arange(a.offset, a.stop or len(ue_traj), a.every)
    if a.max_steps:
        steps = steps[: a.max_steps]
    U, NT = len(ues), len(names)
    snr = np.zeros((NT, len(steps), U), np.float32)
    los = np.zeros((NT, len(steps), U), np.uint8)
    import time
    t0 = time.time()
    for k, t in enumerate(steps):
        for i in range(U):
            scene.get(f"ue{i}").position = ue_traj[t, i].tolist()
        for j, o in enumerate(objs):
            o.position = blk_traj[t, j].tolist()
        paths = solver(scene, max_depth=cfg["max_depth"], los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=True, seed=cfg["seed"])
        A = paths.a
        A = (A[0].numpy() + 1j * A[1].numpy()) if isinstance(A, (tuple, list)) else A.numpy()
        A = np.asarray(A)                                  # [rx, rx_ant, tx, tx_ant, paths]
        H = A.sum(axis=-1)                                 # [rx, 2, tx, 64]
        gain = (np.abs(np.einsum("ratE,Eb->rtab", H, W)) ** 2).sum(axis=2)   # [rx, tx, beam]
        bs = cfg["p_tx_dbm"] + 10 * np.log10(np.maximum(gain, 1e-20)) - cfg["n0_dbm"]
        snr[:, k] = bs.max(-1).T
        inter = np.asarray(paths.interactions.numpy())     # [depth, rx, tx, paths]
        valid = np.asarray(paths.valid.numpy())            # [rx, tx, paths]
        los[:, k] = (valid & np.all(inter == 0, axis=0)).any(-1).T
        if (k + 1) % 50 == 0 or k == len(steps) - 1:
            el = time.time() - t0
            print(f"  {k + 1}/{len(steps)}  {el / (k + 1):.2f} s/step  eta {el / (k + 1) * (len(steps) - k - 1) / 60:.0f} min",
                  flush=True)
    err = snr[0] - stored["snr"][steps]
    print(f"gNB 1 re-trace vs stored SNR: median |diff| {np.median(np.abs(err)):.3f} dB, "
          f"p99 {np.percentile(np.abs(err), 99):.3f} dB")
    os.makedirs(OUT, exist_ok=True)
    tag = f"_{'-'.join(a.only)}_{a.offset}-{a.stop}" if (a.only or a.stop) else ""
    out = os.path.join(OUT, f"{a.split}_run{a.run}_every{a.every}{tag}.npz")
    np.savez_compressed(out, steps=steps, snr=snr, los=los, names=np.array(names),
                        pos=np.array(pos), seed=seed, variant=variant,
                        ground=json.dumps(ground), ue_class=np.array(stored["ue_class"]))
    print("wrote", out)


def analyse(a):
    import dataset
    res = {}
    rows = {n: dict(blk=0, usable=0, strong=0, better=0, joint=0, all=0, blk_u=0, usable_u=0)
            for n in POSITIONS}
    for run in a.runs:
        z = np.load(os.path.join(OUT, f"{a.split}_run{run}_every{a.every}.npz"))
        _, _, stored, _ = run_cfg(a.split, run)
        lab1, R1 = dataset.snr_drop_blockage(stored["snr"], 10.0, return_ref=True)
        st = z["steps"]
        lab1, R1, s1 = lab1[st].astype(bool), R1[st], stored["snr"][st]
        ok = ~np.isnan(R1)
        urllc = np.array([c == "robot" for c in z["ue_class"]])[None, :].repeat(len(st), 0)
        names = list(z["names"])
        for n in POSITIONS:
            s2 = z["snr"][names.index(n)]
            r = rows[n]
            blk = lab1 & ok
            use = s2 >= R1 - 10
            r["blk"] += int(blk.sum())
            r["usable"] += int((blk & use).sum())
            r["strong"] += int((blk & (s2 >= R1 - 3)).sum())
            r["better"] += int((blk & (s2 >= s1 + 10)).sum())
            r["joint"] += int((blk & ~use).sum())
            r["all"] += int(ok.sum())
            r["blk_u"] += int((blk & urllc).sum())
            r["usable_u"] += int((blk & use & urllc).sum())
            # gNB 2 alone, as the serving gNB: its own drop share (relative to its own level)
            res.setdefault(n, {}).setdefault("gnb2_level_db", []).append(float(np.median(s2)))
        res.setdefault("gnb1", {}).setdefault("blocked_share", []).append(float((lab1 & ok).sum() / ok.sum()))
        res["gnb1"].setdefault("level_db", []).append(float(np.median(s1)))
    print(f"{a.split} runs {a.runs}, every {a.every} steps ({10 * a.every} ms); gNB 1 blocked "
          f"share {np.mean(res['gnb1']['blocked_share']):.3f}, median level "
          f"{np.mean(res['gnb1']['level_db']):.1f} dB")
    print(f"{'gNB 2':10s} {'usable':>7s} {'strong':>7s} {'+10 dB':>7s} {'URLLC usable':>13s} "
          f"{'joint outage':>13s} {'gNB1 outage':>12s} {'gNB2 level':>10s}")
    for n, r in rows.items():
        b = max(r["blk"], 1)
        line = dict(usable=r["usable"] / b, strong=r["strong"] / b, better=r["better"] / b,
                    usable_urllc=r["usable_u"] / max(r["blk_u"], 1),
                    joint_outage=r["joint"] / r["all"], gnb1_outage=r["blk"] / r["all"],
                    blocked_steps=r["blk"], gnb2_level_db=float(np.mean(res[n]["gnb2_level_db"])))
        res[n].update(line)
        print(f"{n:10s} {line['usable']:7.1%} {line['strong']:7.1%} {line['better']:7.1%} "
              f"{line['usable_urllc']:13.1%} {line['joint_outage']:13.2%} {line['gnb1_outage']:12.2%} "
              f"{line['gnb2_level_db']:9.1f}")
    with open(os.path.join(OUT, f"summary_{a.split}_every{a.every}.json"), "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--split", default="test_cars")
    t.add_argument("--run", type=int, default=0)
    t.add_argument("--every", type=int, default=5)
    t.add_argument("--offset", type=int, default=0)
    t.add_argument("--max-steps", type=int, default=0)
    t.add_argument("--stop", type=int, default=0, help="last step (exclusive); 0 = end of run")
    t.add_argument("--only", nargs="+", choices=list(POSITIONS), default=None,
                   help="trace only these gNB-2 positions (plus gNB 1)")
    t.add_argument("--variant", default="llvm", choices=["auto", "cuda", "llvm"])
    s = sub.add_parser("analyse")
    s.add_argument("--split", default="test_cars")
    s.add_argument("--runs", type=int, nargs="+", default=[0, 1])
    s.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    trace(a) if a.cmd == "trace" else analyse(a)


if __name__ == "__main__":
    main()
