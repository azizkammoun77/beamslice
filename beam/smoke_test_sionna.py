#!/usr/bin/env python3
"""Sionna RT smoke test (step 1.1).

Loads a built-in street-canyon scene, places one transmitter (gNB) and one
receiver (UE) at 28 GHz, computes the propagation paths on the CPU (LLVM
backend), and prints the per-path and total path gains plus timing.

Run inside the ray-tracing venv:
    source ~/venvs/sionna/bin/activate
    python beam/smoke_test_sionna.py
"""
import time

import numpy as np


def main() -> None:
    t_import = time.time()
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt import PathSolver, PlanarArray, Receiver, Transmitter, load_scene

    import drjit
    print(f"sionna.rt : {rt.__version__}")
    print(f"mitsuba   : {mi.__version__}  (variant: {mi.variant()})")
    print(f"drjit     : {drjit.__version__}")
    print(f"import time: {time.time() - t_import:.1f} s")

    # --- scene ---
    t0 = time.time()
    scene = load_scene(rt.scene.simple_street_canyon)  # ~186 m canyon along x
    scene.frequency = 28e9  # 28 GHz (FR2), as in docs/scenario.md
    bbox = scene.mi_scene.bbox()
    print(f"\nscene: simple_street_canyon  freq={scene.frequency[0]/1e9:.0f} GHz")
    print(f"  bbox min={np.array(bbox.min)}  max={np.array(bbox.max)}")

    # --- single isotropic antenna at each end (enough for a smoke test) ---
    scene.tx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    # gNB 10 m up on the road centreline; UE 1.5 m, 40 m down the street.
    tx = Transmitter(name="gnb", position=[0.0, 0.0, 10.0])
    rx = Receiver(name="ue", position=[40.0, 0.0, 1.5])
    scene.add(tx)
    scene.add(rx)
    print(f"  tx @ {tx.position.numpy().ravel()}   rx @ {rx.position.numpy().ravel()}")

    # --- trace paths ---
    t_trace = time.time()
    solver = PathSolver()
    paths = solver(scene, max_depth=5, los=True, specular_reflection=True,
                   diffuse_reflection=False, refraction=True)
    trace_s = time.time() - t_trace

    # --- path gains from the complex amplitudes a ---
    a = paths.a
    if isinstance(a, (tuple, list)):  # some versions return (real, imag)
        a = a[0].numpy() + 1j * a[1].numpy()
    else:
        a = a.numpy()
    a = np.asarray(a)
    # collapse everything except the path axis; synthetic single-antenna link
    per_path_power = (np.abs(a) ** 2).reshape(-1, a.shape[-1]).sum(axis=0)
    per_path_power = per_path_power[per_path_power > 0]
    total_power = per_path_power.sum()

    tau = np.asarray(paths.tau.numpy()).ravel()
    tau = tau[tau > 0]

    print(f"\npaths traced in {trace_s:.2f} s on CPU")
    print(f"  number of paths : {per_path_power.size}")
    if per_path_power.size:
        gains_db = 10 * np.log10(per_path_power)
        print(f"  per-path gain   : {np.round(np.sort(gains_db)[::-1], 1)} dB")
        print(f"  total path gain : {10 * np.log10(total_power):.1f} dB")
        print(f"  strongest path  : {gains_db.max():.1f} dB")
    if tau.size:
        print(f"  shortest delay  : {tau.min() * 1e9:.1f} ns "
              f"(~{tau.min() * 3e8:.1f} m) ; LOS distance ~ {np.linalg.norm([40, 0, 8.5]):.1f} m")

    print(f"\ntotal wall time : {time.time() - t_import:.1f} s")


if __name__ == "__main__":
    main()
