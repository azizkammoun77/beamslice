#!/usr/bin/env python3
"""Pre-flight data sanity for generated HDF5 files (split files or single-run files).

Per file: the schema matches docs/phase1-data.md §7 (file attrs, run attrs, datasets,
dtypes, shapes), no NaN/inf, internal consistency (snr_db = max over beams, best_beam =
argmax, 0 <= best_beam < n_beam, time axis = k * dt), and the SNR-drop vs LOS-lost
confusion matrix over all UE-steps.

    python beam/tests/preflight_data.py FILE.h5 [FILE.h5 ...]
    python beam/tests/preflight_data.py --same A.h5 B.h5     # determinism (same seed)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from dataset import snr_drop_blockage  # noqa: E402

FILE_ATTRS = {"freq_hz", "n_az", "n_el", "n_beam", "dt_ms", "scene", "tx_pos", "p_tx_dbm",
              "n0_dbm", "sionna_rt_version", "git_commit", "created_utc"}
RUN_ATTRS = {"seed", "n_ue", "n_bus", "n_truck", "n_blocker", "duration_s", "ue_class",
             "blocker_kind"}
# name -> (dtype, shape spec using T, U, B=n_blocker, K=n_beam)
DATASETS = {
    "time_s": (np.float32, ("T",)),
    "positions": (np.float32, ("T", "U", 3)),
    "bus_pos": (np.float32, ("T", "B", 3)),
    "beam_snr_db": (np.float32, ("T", "U", "K")),
    "snr_db": (np.float32, ("T", "U")),
    "best_beam": (np.int16, ("T", "U")),
    "los_blocked": (np.uint8, ("T", "U")),
}
# attrs that legitimately differ between two runs of the same seed
VOLATILE_ATTRS = {"created_utc", "gen_seconds", "ms_per_step_steady"}
# Determinism: the multithreaded Dr.Jit backend (and GPU atomics) sum floats in a varying
# order. Mostly that only moves SNRs in the last bits, but in complex geometry (etoile) a
# ray near an edge can find a weak path in one run and not the other, which moves a weak
# beam's SNR by several dB (single-threaded runs are bit-identical). The check therefore
# requires: discrete outputs (positions, best beam, LOS, time) and the SNR-drop labels
# exactly identical; per-beam SNR |diff| at the 99th percentile <= BEAM_P99_TOL; best-beam
# SNR |diff| everywhere <= BEST_TOL.
BEAM_P99_TOL = 0.01   # dB
BEST_TOL = 0.5        # dB


def check_file(path):
    import h5py
    errs, conf = [], np.zeros((2, 2), dtype=np.int64)
    with h5py.File(path, "r") as h:
        # a merged split that mixes scenes (train_gen, val_gen) keeps scene / tx_pos per run
        mixed = str(h.attrs.get("scene", "")).startswith("procedural")
        missing = FILE_ATTRS - set(h.attrs) - ({"tx_pos"} if mixed else set())
        run_attrs = RUN_ATTRS | ({"scene", "tx_pos"} if mixed else set())
        if missing:
            errs.append(f"file attrs missing {sorted(missing)}")
        K, dt = int(h.attrs["n_beam"]), float(h.attrs["dt_ms"])
        runs = sorted(k for k in h.keys() if k.startswith("run_"))
        if not runs:
            errs.append("no run_* groups")
        for r in runs:
            g = h[r]
            miss = run_attrs - set(g.attrs)
            if miss:
                errs.append(f"{r}: run attrs missing {sorted(miss)}")
            if set(g.keys()) != set(DATASETS):
                errs.append(f"{r}: datasets {sorted(g.keys())} != {sorted(DATASETS)}")
                continue
            T = int(round(float(g.attrs["duration_s"]) * 1000 / dt))
            dims = dict(T=T, U=int(g.attrs["n_ue"]), B=int(g.attrs["n_blocker"]), K=K)
            d = {k: g[k][:] for k in DATASETS}
            for k, (dtype, spec) in DATASETS.items():
                shape = tuple(dims.get(s, s) for s in spec)
                if d[k].dtype != dtype or d[k].shape != shape:
                    errs.append(f"{r}/{k}: {d[k].dtype}{d[k].shape} != {np.dtype(dtype)}{shape}")
                if np.issubdtype(d[k].dtype, np.floating) and not np.isfinite(d[k]).all():
                    errs.append(f"{r}/{k}: {np.size(d[k]) - np.isfinite(d[k]).sum()} NaN/inf")
            if errs:
                continue
            if not np.allclose(d["snr_db"], d["beam_snr_db"].max(axis=2)):
                errs.append(f"{r}: snr_db != max over beams")
            if not np.array_equal(d["best_beam"], d["beam_snr_db"].argmax(axis=2)):
                errs.append(f"{r}: best_beam != argmax over beams")
            if not np.allclose(d["time_s"], np.arange(T) * dt / 1000):
                errs.append(f"{r}: time_s is not k*dt")
            if not set(np.unique(d["los_blocked"])) <= {0, 1}:
                errs.append(f"{r}: los_blocked not binary")
            if len(g.attrs["ue_class"]) != dims["U"] or len(g.attrs["blocker_kind"]) != dims["B"]:
                errs.append(f"{r}: ue_class / blocker_kind length mismatch")
            snr = snr_drop_blockage(d["snr_db"], dt).astype(bool).ravel()
            los = d["los_blocked"].astype(bool).ravel()
            for a in (0, 1):
                for b in (0, 1):
                    conf[a, b] += np.sum((snr == a) & (los == b))
    return errs, conf, len(runs)


def same_data(a, b):
    """Determinism of two runs with the same seed (see BEAM_P99_TOL / BEST_TOL above).
    Returns (failures, notes on tolerated float differences)."""
    import h5py
    diffs, notes = [], []
    with h5py.File(a, "r") as ha, h5py.File(b, "r") as hb:
        for k in sorted((set(ha.attrs) | set(hb.attrs)) - VOLATILE_ATTRS):
            if not np.array_equal(np.asarray(ha.attrs.get(k)), np.asarray(hb.attrs.get(k))):
                diffs.append(f"attr {k}")
        dt = float(ha.attrs["dt_ms"])
        for r in sorted(set(ha.keys()) | set(hb.keys())):
            if r not in ha or r not in hb:
                diffs.append(f"group {r} missing in one file")
                continue
            ga, gb = ha[r], hb[r]
            for k in sorted(set(ga.keys()) | set(gb.keys())):
                if k not in ga or k not in gb:
                    diffs.append(f"{r}/{k} missing in one file")
                    continue
                if ga[k].shape != gb[k].shape:
                    diffs.append(f"{r}/{k} shape {ga[k].shape} vs {gb[k].shape}")
                    continue
                xa, xb = ga[k][:], gb[k][:]
                d = np.abs(xa.astype(float) - xb.astype(float))
                if k == "beam_snr_db":
                    p99 = float(np.percentile(d, 99))
                    (notes if p99 <= BEAM_P99_TOL else diffs).append(
                        f"{r}/{k} p99 |diff| {p99:.2g} dB (max {d.max():.2g})")
                elif k == "snr_db":
                    (notes if d.max() <= BEST_TOL else diffs).append(
                        f"{r}/{k} max |diff| {d.max():.2g} dB")
                elif not np.array_equal(xa, xb):
                    diffs.append(f"{r}/{k} (max |diff| {d.max():.3g})")
            if "snr_db" in ga and "snr_db" in gb and ga["snr_db"].shape == gb["snr_db"].shape:
                la = snr_drop_blockage(ga["snr_db"][:], dt)
                lb = snr_drop_blockage(gb["snr_db"][:], dt)
                if not np.array_equal(la, lb):
                    diffs.append(f"{r}: SNR-drop labels differ at {int((la != lb).sum())} UE-steps")
    return diffs, notes


def main(argv):
    if argv[:1] == ["--same"]:
        diffs, notes = same_data(argv[1], argv[2])
        msg = ", ".join(diffs) if diffs else (
            "discrete outputs + labels identical; " + ", ".join(notes))
        print(("PASS" if not diffs else "FAIL") + "  determinism: " + msg)
        return 0 if not diffs else 1
    bad = 0
    for path in argv:
        errs, c, n = check_file(path)
        tot = max(c.sum(), 1)
        print(f"{'PASS' if not errs else 'FAIL'}  {os.path.basename(path)} ({n} runs)"
              + "".join(f"\n      - {e}" for e in errs[:10]))
        if not errs:
            print(f"      SNR-drop {100 * c[1].sum() / tot:.1f}% | LOS-lost "
                  f"{100 * c[:, 1].sum() / tot:.1f}% of {c.sum()} UE-steps")
            print("      confusion (rows SNR-drop 0/1, cols LOS-lost 0/1, % of UE-steps): "
                  f"[[{100 * c[0, 0] / tot:.1f} {100 * c[0, 1] / tot:.1f}] "
                  f"[{100 * c[1, 0] / tot:.1f} {100 * c[1, 1] / tot:.1f}]]")
        bad += bool(errs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
