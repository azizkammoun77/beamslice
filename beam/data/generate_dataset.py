#!/usr/bin/env python3
"""Generate a ray-traced beam/link/blockage dataset with Sionna RT.

See docs/phase1-data.md for the design. For every time step and every UE we trace
the channel from an 8x8 gNB UPA, apply a 64-beam DFT codebook, and record the
per-beam SNR, the serving beam, the serving SNR, and whether the LOS path is
blocked. Output is one HDF5 file (one group per run).

Run in the ray-tracing venv:
    source ~/venvs/sionna/bin/activate
    python beam/data/generate_dataset.py --config beam/data/pilot.yaml
Any config key can be overridden on the CLI, e.g. --duration-s 2 --n-ue 2.
"""
import argparse
import datetime as dt
import json
import subprocess
import time

import numpy as np
import yaml

try:
    from scenes import procedural          # run as a script from beam/data
except ImportError:                         # imported as beam.data.generate_dataset
    from beam.data.scenes import procedural


# --------------------------------------------------------------------------- #
# DFT codebook
# --------------------------------------------------------------------------- #
def dft_codebook(n_az: int, n_el: int) -> np.ndarray:
    """2-D DFT grid-of-beams for an (n_el x n_az) UPA.

    Returns W with shape [n_el*n_az, n_az*n_el]: each column is a unit-norm beam
    weight over the array elements. Element order is row-major (el, az), matching
    Sionna's PlanarArray(num_rows=n_el, num_cols=n_az).
    """
    def dft(n):
        k = np.arange(n)
        return np.exp(-2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)

    w = np.kron(dft(n_el), dft(n_az))  # [n_el*n_az, n_el*n_az]
    return w.astype(np.complex64)


# --------------------------------------------------------------------------- #
# UE trajectories and bus trajectories (deterministic given the seed)
# --------------------------------------------------------------------------- #
def make_ues(rng, n_ue, x_range, sidewalk_y, speed_robot, speed_ped, ue_height,
             n_ue_plus=None, sidewalk_y_neg=None):
    """One dict per UE: start position, velocity, class.

    n_ue_plus: how many UEs go on the +y sidewalk (the first n_ue_plus UEs); the rest
    go on -y. None = alternate in pairs (UEs 0,1 on +y, 2,3 on -y, ...).
    sidewalk_y_neg: y of the -y sidewalk (default -sidewalk_y); per-scene override,
    e.g. where parked cars occupy y = -4.
    """
    y_neg = -sidewalk_y if sidewalk_y_neg is None else sidewalk_y_neg
    ues = []
    for i in range(n_ue):
        is_robot = (i % 2 == 0)
        speed = rng.uniform(*speed_robot) if is_robot else rng.uniform(*speed_ped)
        direction = rng.choice([-1.0, 1.0])
        plus = (i % 4 < 2) if n_ue_plus is None else (i < n_ue_plus)
        y = sidewalk_y if plus else y_neg  # both sidewalks
        x0 = rng.uniform(*x_range)
        ues.append(dict(
            pos=np.array([x0, y, ue_height], dtype=np.float64),
            vel=np.array([direction * speed, 0.0, 0.0], dtype=np.float64),
            cls="robot" if is_robot else "ped",
        ))
    return ues


def make_blockers(rng, specs, x_range):
    """Buses and trucks as movable cuboids.

    specs: list of dicts (kind, count, length, width, height, lane_y, speed).
    Returns one dict per blocker with pos (cuboid CENTRE, z = height/2 so it sits
    on the ground), vel, dims [l, w, h], kind. Blockers alternate lanes/directions.
    """
    blockers = []
    for spec in specs:
        for _ in range(spec["count"]):
            direction = 1.0 if len(blockers) % 2 == 0 else -1.0
            y = spec["lane_y"] if direction > 0 else -spec["lane_y"]
            x0 = rng.uniform(*x_range)
            blockers.append(dict(
                pos=np.array([x0, y, spec["height"] / 2.0], dtype=np.float64),
                vel=np.array([direction * spec["speed"], 0.0, 0.0], dtype=np.float64),
                dims=np.array([spec["length"], spec["width"], spec["height"]], dtype=np.float64),
                kind=spec["kind"],
            ))
    return blockers


def reflect(pos, vel, lo, hi):
    """Advance 1-D position with reflection at [lo, hi] (keeps movers in-scene)."""
    if pos < lo:
        return lo + (lo - pos), -vel
    if pos > hi:
        return hi - (pos - hi), -vel
    return pos, vel


# --------------------------------------------------------------------------- #
# Per-UE channel features from a solved Paths object
# --------------------------------------------------------------------------- #
def beam_features(paths, W, p_tx_dbm, n0_dbm):
    """Return per-beam SNR [n_ue, n_beam], best beam [n_ue], serving SNR [n_ue]."""
    a = paths.a
    a = (a[0].numpy() + 1j * a[1].numpy()) if isinstance(a, (tuple, list)) else a.numpy()
    a = np.asarray(a)  # [n_rx, n_rx_ant, n_tx=1, n_tx_ant=64, n_paths]
    # narrowband channel: sum path coefficients -> H[n_rx, n_rx_ant, n_tx_ant]
    H = a[:, :, 0, :, :].sum(axis=-1)                      # [n_rx, 2, 64]
    HW = np.einsum("rae,eb->rab", H, W)                    # [n_rx, 2, n_beam]
    gain = (np.abs(HW) ** 2).sum(axis=1)                   # [n_rx, n_beam] (MRC over UE ant)
    gain = np.maximum(gain, 1e-20)
    beam_snr_db = (p_tx_dbm + 10.0 * np.log10(gain) - n0_dbm).astype(np.float32)
    best = np.argmax(beam_snr_db, axis=1).astype(np.int16)
    serving_snr = beam_snr_db[np.arange(beam_snr_db.shape[0]), best].astype(np.float32)
    return beam_snr_db, best, serving_snr


def los_flags(paths, n_ue):
    """1 if the direct (zero-interaction) LOS path is present for the UE, else 0."""
    inter = np.asarray(paths.interactions.numpy())  # [depth, n_rx, n_tx, n_paths]
    valid = np.asarray(paths.valid.numpy())         # [n_rx, n_tx, n_paths]
    out = np.zeros(n_ue, dtype=np.uint8)
    for i in range(n_ue):
        has_los = any(valid[i, 0, p] and np.all(inter[:, i, 0, p] == 0)
                      for p in range(valid.shape[-1]))
        out[i] = 1 if has_los else 0
    return out  # 1 = LOS present; blockage label = 1 - this


# --------------------------------------------------------------------------- #
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       text=True).strip()
    except Exception:
        return "unknown"


NUMERIC_KEYS = ["freq_hz", "p_tx_dbm", "n0_dbm", "bus_speed", "duration_s", "dt_ms"]


def load_config(path, overrides=None):
    """YAML base -> per-scene overrides (`scene_overrides[scene]`) -> explicit overrides.

    A procedural scene (`gen_<scene_seed>`, beam/data/scenes/procedural.py) first gets its
    placement keys (gNB, lanes, sidewalks, blocker sizes) from its scene seed.

    Explicit overrides (CLI / caller) always win over the per-scene placement.
    """
    with open(path) as f:
        cfg = yaml.safe_load(f)
    overrides = {k.replace("-", "_"): v for k, v in (overrides or {}).items() if v is not None}
    scene = overrides.get("scene", cfg["scene"])
    if procedural.is_procedural(scene):       # gen_<seed>: placement from the scene seed
        cfg.update(procedural.placement(scene))
    cfg.update((cfg.get("scene_overrides") or {}).get(scene, {}))
    cfg.update(overrides)
    # coerce numeric keys that YAML may read as strings (e.g. "28.0e9")
    for k in NUMERIC_KEYS:
        cfg[k] = float(cfg[k])
    return cfg


def blocker_specs(cfg):
    specs = [dict(kind="bus", count=cfg["n_bus"], length=cfg["bus_len"],
                  width=cfg["bus_width"], height=cfg["bus_height"],
                  lane_y=cfg["bus_lane_y"], speed=cfg["bus_speed"])]
    if int(cfg.get("n_truck", 0)) > 0:
        specs.append(dict(kind="truck", count=int(cfg["n_truck"]),
                          length=float(cfg["truck_len"]), width=float(cfg["truck_width"]),
                          height=float(cfg["truck_height"]),
                          lane_y=float(cfg.get("truck_lane_y", cfg["bus_lane_y"])),
                          speed=float(cfg.get("truck_speed", cfg["bus_speed"]))))
    return specs


def simulate_mobility(cfg):
    """All UE / blocker trajectories for a run, from the run seed (no ray tracing).

    Returns (ues, blockers, positions [T, U, 3], bus_pos [T, B, 3]). ues/blockers are
    the initial-state dicts (pos at t=0 before the first step). Used by the generator
    and by the pre-flight position checks, so both see exactly the same motion.
    """
    rng = np.random.default_rng(cfg["seed"])
    T = int(round(cfg["duration_s"] / (cfg["dt_ms"] / 1000.0)))
    dt_s = cfg["dt_ms"] / 1000.0
    xr, bus_xr = tuple(cfg["ue_x_range"]), tuple(cfg["bus_x_range"])
    ues = make_ues(rng, cfg["n_ue"], xr, cfg["sidewalk_y"],
                   cfg["speed_robot"], cfg["speed_ped"], cfg["ue_height"],
                   cfg.get("n_ue_plus"), cfg.get("sidewalk_y_neg"))
    blockers = make_blockers(rng, blocker_specs(cfg), bus_xr)
    init_u = [dict(u, pos=u["pos"].copy(), vel=u["vel"].copy()) for u in ues]
    init_b = [dict(b, pos=b["pos"].copy(), vel=b["vel"].copy()) for b in blockers]
    positions = np.zeros((T, len(ues), 3))
    bus_pos = np.zeros((T, len(blockers), 3))
    for t in range(T):
        for i, u in enumerate(ues):
            u["pos"] += u["vel"] * dt_s
            u["pos"][0], u["vel"][0] = reflect(u["pos"][0], u["vel"][0], *xr)
            positions[t, i] = u["pos"]
        for j, b in enumerate(blockers):
            b["pos"] += b["vel"] * dt_s
            b["pos"][0], b["vel"][0] = reflect(b["pos"][0], b["vel"][0], *bus_xr)
            bus_pos[t, j] = b["pos"]
    return init_u, init_b, positions, bus_pos


def street_frame(cfg):
    """(origin [x, y], heading in rad) of the local street frame in the scene.

    All placement keys (tx_pos, ue_x_range, sidewalk_y, lanes, ...) are in the local
    frame: x along the street, y across it. `street_frame: {origin: [x, y],
    heading_deg: a}` rotates by a (counter-clockwise) and then shifts by origin. Unset =
    identity, so scenes whose street runs along the scene x axis need nothing.
    """
    f = cfg.get("street_frame") or {}
    return (np.asarray(f.get("origin", [0.0, 0.0]), dtype=np.float64),
            float(np.deg2rad(f.get("heading_deg", 0.0))))


def to_scene(cfg, p, is_vector=False):
    """Local street-frame points (or vectors) [..., 3] -> scene frame."""
    origin, th = street_frame(cfg)
    p = np.asarray(p, dtype=np.float64)
    if th == 0.0 and not origin.any():
        return p.copy()
    c, s = np.cos(th), np.sin(th)
    out = p.copy()
    out[..., 0] = c * p[..., 0] - s * p[..., 1]
    out[..., 1] = s * p[..., 0] + c * p[..., 1]
    if not is_vector:
        out[..., :2] += origin
    return out


VARIANTS = {"cuda": "cuda_ad_mono_polarized", "llvm": "llvm_ad_mono_polarized"}
WARMUP_STEPS = 20   # excluded from the steady-state ms/step (Dr.Jit JIT compilation)


def scene_file(rt, name):
    """XML of a built-in Sionna scene (`rt.scene.<name>`) or of a procedural one."""
    return procedural.scene_xml(name) if procedural.is_procedural(name) else getattr(rt.scene, name)


def pick_variant(pref="auto"):
    """Set the Mitsuba variant BEFORE sionna.rt is imported; return its name.

    auto: CUDA (GPU) if it initialises, else LLVM (CPU). Setting the CUDA variant on a
    machine without a usable GPU raises ImportError, which triggers the fallback.
    """
    import mitsuba as mi
    order = {"auto": ["cuda", "llvm"], "cuda": ["cuda"], "llvm": ["llvm"]}[pref]
    errors = []
    for k in order:
        try:
            mi.set_variant(VARIANTS[k])
            return VARIANTS[k]
        except Exception as e:  # noqa: BLE001 - report every failed backend
            errors.append(f"{VARIANTS[k]}: {type(e).__name__}: {str(e)[:120]}")
    raise RuntimeError("no usable Mitsuba variant: " + " | ".join(errors))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    # overrides
    for k in ["scene", "out"]:
        ap.add_argument(f"--{k}")
    ap.add_argument("--n-ue", type=int)
    ap.add_argument("--n-ue-plus", type=int, help="UEs on the +y sidewalk (default: alternate)")
    ap.add_argument("--n-bus", type=int)
    ap.add_argument("--n-truck", type=int)
    ap.add_argument("--duration-s", type=float)
    ap.add_argument("--dt-ms", type=float)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--variant", choices=["auto", "cuda", "llvm"], default="auto",
                    help="Mitsuba backend: auto = GPU (CUDA) if available, else CPU (LLVM)")
    args = ap.parse_args()

    cfg = load_config(args.config, {k: v for k, v in vars(args).items()
                                    if k not in ("config", "variant")})

    variant = pick_variant(args.variant)
    print(f"mitsuba variant: {variant} ({'GPU' if variant.startswith('cuda') else 'CPU'})")
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt import (PathSolver, PlanarArray, Receiver, SceneObject,
                           Transmitter, load_scene)

    n_steps = int(round(cfg["duration_s"] / (cfg["dt_ms"] / 1000.0)))
    dt_s = cfg["dt_ms"] / 1000.0
    n_az, n_el = cfg["n_az"], cfg["n_el"]
    n_beam = n_az * n_el
    W = dft_codebook(n_az, n_el)

    # ---- scene + arrays + gNB ----
    scene = load_scene(scene_file(rt, cfg["scene"]))
    scene.frequency = cfg["freq_hz"]
    scene.tx_array = PlanarArray(num_rows=n_el, num_cols=n_az, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=2, pattern="iso", polarization="V")
    # placement is computed in the local street frame and mapped to the scene; a rotated
    # frame also yaws the gNB array (boresight along the street, as in the canyon), the
    # UE arrays and the blocker boxes
    _, yaw = street_frame(cfg)
    orient = {} if yaw == 0.0 else {"orientation": [yaw, 0.0, 0.0]}
    tx_scene = to_scene(cfg, cfg["tx_pos"])
    scene.add(Transmitter("gnb", tx_scene.tolist(), **orient))

    # ---- UEs (receivers) and buses (movable cuboids); motion precomputed ----
    ues, blockers, ue_traj, blk_traj = simulate_mobility(cfg)
    ue_traj, blk_traj = to_scene(cfg, ue_traj), to_scene(cfg, blk_traj)
    for i, u in enumerate(ues):
        scene.add(Receiver(f"ue{i}", to_scene(cfg, u["pos"]).tolist(), **orient))
    n_blk = len(blockers)
    bus_objs = []
    for j, b in enumerate(blockers):
        obj = SceneObject(mi_mesh=mi.load_dict({"type": "cube"}), name=f"blk{j}",
                          radio_material=scene.radio_materials[cfg["bus_material"]])
        # unit cube spans 2 m; scale to this blocker's length x width x height
        obj.scaling = (b["dims"] / 2.0).tolist()
        if yaw != 0.0:
            obj.orientation = [yaw, 0.0, 0.0]
        obj.position = to_scene(cfg, b["pos"]).tolist()
        obj.velocity = to_scene(cfg, b["vel"], is_vector=True).tolist()
        scene.edit(add=obj)
        bus_objs.append(obj)

    solver = PathSolver()
    p_tx, n0, md = cfg["p_tx_dbm"], cfg["n0_dbm"], cfg["max_depth"]

    # ---- storage ----
    T, U = n_steps, cfg["n_ue"]
    time_s = np.zeros(T, dtype=np.float32)
    positions = np.zeros((T, U, 3), dtype=np.float32)
    bus_pos = np.zeros((T, n_blk, 3), dtype=np.float32)
    beam_snr_db = np.zeros((T, U, n_beam), dtype=np.float32)
    snr_db = np.zeros((T, U), dtype=np.float32)
    best_beam = np.zeros((T, U), dtype=np.int16)
    los_blocked = np.zeros((T, U), dtype=np.uint8)

    n_truck = int(cfg.get("n_truck", 0))
    print(f"generating {T} steps x {U} UEs x {n_blk} blockers "
          f"({cfg['n_bus']} bus + {n_truck} truck) "
          f"(dt={cfg['dt_ms']} ms, max_depth={md}, {n_beam} beams)")
    t_start = time.time()
    for t in range(T):
        # apply this step's UE and blocker (bus/truck) positions
        for i in range(U):
            scene.get(f"ue{i}").position = ue_traj[t, i].tolist()
            positions[t, i] = ue_traj[t, i]
        for j in range(n_blk):
            bus_objs[j].position = blk_traj[t, j].tolist()
            bus_pos[t, j] = blk_traj[t, j]

        paths = solver(scene, max_depth=md, los=True, specular_reflection=True,
                       diffuse_reflection=False, refraction=True, seed=cfg["seed"])
        bsnr, best, ssnr = beam_features(paths, W, p_tx, n0)
        beam_snr_db[t] = bsnr
        best_beam[t] = best
        snr_db[t] = ssnr
        los_blocked[t] = 1 - los_flags(paths, U)
        time_s[t] = t * dt_s
        if t + 1 == min(WARMUP_STEPS, T - 1):
            t_warm = time.time()

        if (t + 1) % 100 == 0 or t == T - 1:
            el = time.time() - t_start
            print(f"  step {t+1}/{T}  {1000*el/(t+1):.0f} ms/step  "
                  f"(elapsed {el:.0f}s, eta {el/(t+1)*(T-t-1):.0f}s)")

    gen_s = time.time() - t_start
    warm_n = min(WARMUP_STEPS, T - 1)
    steady_ms = 1000 * (time.time() - t_warm) / max(1, T - warm_n)

    # ---- write HDF5 ----
    import h5py
    import os
    os.makedirs(os.path.dirname(cfg["out"]), exist_ok=True)
    with h5py.File(cfg["out"], "w") as h:
        h.attrs.update(dict(freq_hz=cfg["freq_hz"], n_az=n_az, n_el=n_el, n_beam=n_beam,
                            dt_ms=cfg["dt_ms"], scene=cfg["scene"], tx_pos=tx_scene,
                            street_origin=street_frame(cfg)[0],
                            street_heading_deg=float(np.rad2deg(yaw)),
                            p_tx_dbm=p_tx, n0_dbm=n0, max_depth=md,
                            sionna_rt_version=rt.__version__, git_commit=git_commit(),
                            created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                            gen_seconds=gen_s, ms_per_step_steady=steady_ms,
                            mitsuba_variant=variant))
        g = h.create_group("run_000")
        # scene per run too: a split can mix scenes (procedural train_gen / val_gen)
        g.attrs.update(dict(scene=cfg["scene"], tx_pos=tx_scene, sidewalk_y=cfg["sidewalk_y"],
                            bus_lane_y=cfg["bus_lane_y"]))
        if procedural.is_procedural(cfg["scene"]):
            g.attrs["scene_params"] = json.dumps(procedural.sample_street(
                procedural.scene_seed(cfg["scene"])))
            g.attrs["scene_gen_version"] = procedural.GEN_VERSION
        g.attrs.update(dict(seed=cfg["seed"], n_ue=U, n_bus=cfg["n_bus"],
                            n_truck=n_truck, n_blocker=n_blk,
                            duration_s=cfg["duration_s"],
                            ue_class=[u["cls"] for u in ues],
                            blocker_kind=[b["kind"] for b in blockers]))
        for name, arr in [("time_s", time_s), ("positions", positions), ("bus_pos", bus_pos),
                          ("beam_snr_db", beam_snr_db), ("snr_db", snr_db),
                          ("best_beam", best_beam), ("los_blocked", los_blocked)]:
            g.create_dataset(name, data=arr, compression="gzip")

    blk = 100.0 * los_blocked.mean()
    print(f"\ndone in {gen_s:.0f}s ({1000*gen_s/T:.0f} ms/step, steady {steady_ms:.0f} ms/step "
          f"after {warm_n} warm-up steps, {variant}). blockage={blk:.1f}% of UE-steps")
    print(f"wrote {cfg['out']}")


if __name__ == "__main__":
    main()
