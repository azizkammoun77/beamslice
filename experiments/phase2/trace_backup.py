#!/usr/bin/env python3
"""gNB-2 SNR (opposite facade, 50 m along) while gNB 1 is lost, on several scenes
(docs/phase2-design.md §9.1). Only the 100 ms blocks in which some UE has gNB 1 below -5 dB are
traced (at the block's middle step): elsewhere gNB 2 is not needed. Same codebook, power,
noise and solver as the dataset; the first traced steps also re-trace gNB 1 as a check.
test_etoile_final is refused.

  ~/venvs/sionna/bin/python experiments/phase2/trace_backup.py --split val_gen --run 0
  -> experiments/results/phase2/backup/<split>_run<k>.npz
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "beam", "data"))
sys.path.insert(0, os.path.join(REPO, "beam", "colab"))
OUT = os.path.join(REPO, "experiments", "results", "phase2", "backup")
SPLITS_OK = ("test_cars", "test_seen", "test_etoile", "val_shift", "val_gen")
THR, BLOCK, N_CHECK = -5.0, 10, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=SPLITS_OK)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--max-blocks", type=int, default=0)
    a = ap.parse_args()
    out = os.path.join(OUT, f"{a.split}_run{a.run}.npz")
    if os.path.exists(out) and not a.max_blocks:
        print("exists", out)
        return
    import h5py
    import generate_dataset as gen
    import run_plan
    with h5py.File(os.path.join(REPO, "data", "raw", "beam", "full", f"{a.split}.h5"), "r") as f:
        g = f[sorted(f.keys())[a.run]]
        seed, snr1 = int(g.attrs["seed"]), g["snr_db"][:]
        pos, bus = g["positions"][:], g["bus_pos"][:]
        name = str(g.attrs.get("scene", f.attrs["scene"]))
        tx1 = np.asarray(g.attrs["tx_pos"] if "tx_pos" in g.attrs else f.attrs["tx_pos"], float)
    cfg = gen.load_config(run_plan.CONFIG, dict(scene=name, seed=seed, duration_s=run_plan.DURATION,
                                                **run_plan.SETTINGS))
    assert np.allclose(gen.to_scene(cfg, cfg["tx_pos"]), tx1, atol=1e-3), "gNB 1 position differs"
    xm = 0.5 * sum(cfg["ue_x_range"])                       # middle of the walked stretch
    t0x, t0y, t0z = (float(v) for v in cfg["tx_pos"])
    local2 = [t0x + (50.0 if t0x <= xm else -50.0), -t0y, t0z]   # opposite facade, towards the middle
    low = snr1 < THR
    T = len(low) // BLOCK * BLOCK
    blocks = np.flatnonzero(low[:T].reshape(-1, BLOCK, low.shape[1]).any((1, 2)))
    if a.max_blocks:
        blocks = blocks[:a.max_blocks]
    steps = blocks * BLOCK + BLOCK // 2
    os.makedirs(OUT, exist_ok=True)
    U = snr1.shape[1]
    s2 = np.full((T // BLOCK, U), np.nan, np.float32)
    ground, err = float("nan"), [0.0]
    if len(blocks):
        gen.pick_variant("auto")
        import mitsuba as mi
        import sionna.rt as rt
        from sionna.rt import PathSolver, PlanarArray, Receiver, SceneObject, Transmitter, load_scene
        ues, blockers, ue_traj, blk_traj = gen.simulate_mobility(cfg)
        ue_traj, blk_traj = gen.to_scene(cfg, ue_traj), gen.to_scene(cfg, blk_traj)
        dev = max(np.abs(ue_traj - pos).max(), np.abs(blk_traj - bus).max())
        assert dev < 1e-3, f"mobility does not reproduce the stored run ({dev:.3g} m)"
        scene = load_scene(gen.scene_file(rt, name))
        scene.frequency = cfg["freq_hz"]
        scene.tx_array = PlanarArray(num_rows=cfg["n_el"], num_cols=cfg["n_az"], pattern="iso", polarization="V")
        scene.rx_array = PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
        yaw = gen.street_frame(cfg)[1]
        orient = {} if yaw == 0.0 else {"orientation": [yaw, 0.0, 0.0]}
        p2 = gen.to_scene(cfg, local2)
        ray = mi.Ray3f(o=mi.Point3f(float(p2[0]), float(p2[1]), 200.0), d=mi.Vector3f(0, 0, -1))
        si = scene.mi_scene.ray_intersect(ray)
        ground = float(200.0 - si.t[0]) if bool(si.is_valid()[0]) else float("nan")
        print(f"{a.split} run {a.run} {name}: gNB 2 local {np.round(local2, 1)}, surface under it {ground:.2f} m, "
              f"{len(blocks)} blocks", flush=True)
        scene.add(Transmitter("gnb1", tx1.tolist(), **orient))
        scene.add(Transmitter("gnb2", p2.tolist(), **orient))
        for i, u in enumerate(ues):
            scene.add(Receiver(f"ue{i}", ue_traj[0, i].tolist(), **orient))
        objs = []
        for j, b in enumerate(blockers):
            o = SceneObject(mi_mesh=mi.load_dict({"type": "cube"}), name=f"blk{j}",
                            radio_material=scene.radio_materials[cfg["bus_material"]])
            o.scaling = (b["dims"] / 2.0).tolist()
            if yaw != 0.0:
                o.orientation = [yaw, 0.0, 0.0]
            o.position = blk_traj[0, j].tolist()
            scene.edit(add=o)
            objs.append(o)
        W, solver, t0 = gen.dft_codebook(cfg["n_az"], cfg["n_el"]), PathSolver(), time.time()
        for k, (b, t) in enumerate(zip(blocks, steps)):
            if k == N_CHECK:
                scene.remove("gnb1")
            for i in range(U):
                scene.get(f"ue{i}").position = ue_traj[t, i].tolist()
            for j, o in enumerate(objs):
                o.position = blk_traj[t, j].tolist()
            paths = solver(scene, max_depth=cfg["max_depth"], los=True, specular_reflection=True,
                           diffuse_reflection=False, refraction=True, seed=cfg["seed"])
            A = paths.a
            A = (A[0].numpy() + 1j * A[1].numpy()) if isinstance(A, (tuple, list)) else A.numpy()
            H = np.asarray(A).sum(axis=-1)                       # [rx, 2, tx, 64]
            gain = (np.abs(np.einsum("ratE,Eb->rtab", H, W)) ** 2).sum(axis=2)
            bs = (cfg["p_tx_dbm"] + 10 * np.log10(np.maximum(gain, 1e-20)) - cfg["n0_dbm"]).max(-1)
            s2[b] = bs[:, -1]
            if k < N_CHECK:
                m = snr1[t] > THR
                err += list(np.abs(bs[m, 0] - snr1[t][m]))
        print(f"  {(time.time() - t0) / len(blocks):.2f} s/step; gNB 1 re-trace max |diff| {max(err):.3f} dB", flush=True)
    if a.max_blocks:
        return
    np.savez_compressed(out, s2=s2, blocks=blocks, local2=np.array(local2), ground=ground, scene=name,
                        check_db=max(err))
    use = low[:T].reshape(-1, BLOCK, U).any(1)
    print(f"  wrote {out}; gNB 2 >= -5 dB in {100 * np.mean(s2[use] >= THR) if use.any() else 100:.1f} % of lost UE-blocks", flush=True)


if __name__ == "__main__":
    main()
