#!/usr/bin/env python3
"""Full-dataset run plan + resumable generation (used by generate_full_dataset.ipynb).

Kept as a module so the Colab notebook and the local dry run execute the same code:

    python beam/colab/run_plan.py --out-dir /tmp/dry --duration 2 --seeds-per-split 1

Layout under OUT_DIR (Google Drive on Colab):
    runs/<split>/run_<seed>.h5   one file per run, written as soon as the run is done
                                 (generated locally, copied to <name>.part, then
                                 atomically renamed, so a kill never leaves a partial
                                 file that a resume would mistake for a finished run)
    <split>.h5                   merged split file (one group run_<seed> per run),
                                 rebuilt from runs/ by merge_splits(); idempotent.
Re-running skips every run whose runs/<split>/run_<seed>.h5 already exists, so the plan
can be spread over several sessions: run generate() until the session ends, start a new
one, run it again; status() shows what is done. Merging only happens for complete splits.

GPU: each run picks the Mitsuba variant itself (generate_dataset.py --variant auto:
cuda_ad_mono_polarized if a GPU initialises, else llvm_ad_mono_polarized) and prints it;
benchmark() refuses to continue if a GPU is visible but the CUDA variant was not used.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CONFIG = os.path.join(REPO, "beam", "data", "pilot.yaml")
GENERATOR = os.path.join(REPO, "beam", "data", "generate_dataset.py")

DURATION = 60.0  # s per run (full dataset)
DT_MS = 10.0     # must match beam/data/pilot.yaml
BENCH_SEED = 999  # benchmark run; outside every split
# Per-step cost relative to the canyon, measured in the local CPU dry run (8 UEs, 8
# blockers): canyon ~549 ms, cars 616, etoile 804. Used only for the time projection.
SCENE_COST = {"simple_street_canyon": 1.0, "simple_street_canyon_with_cars": 1.12,
              "etoile": 1.46}
# Blocker/UE density from the local sweep (docs/phase1-data.md §4).
SETTINGS = dict(n_bus=6, n_truck=2, n_ue=8, n_ue_plus=6)

# (split, scene, seeds). Split by whole run / disjoint seeds, never by time step.
PLAN = [
    ("train",       "simple_street_canyon",           list(range(0, 10))),
    ("val",         "simple_street_canyon",           list(range(100, 103))),
    ("test_seen",   "simple_street_canyon",           list(range(200, 203))),
    ("test_cars",   "simple_street_canyon_with_cars", list(range(300, 303))),
    ("test_etoile", "etoile",                         list(range(400, 403))),
]


def check_disjoint(plan=PLAN):
    """Assert no seed is shared between splits (no run-level leakage)."""
    seen = {}
    for split, _, seeds in plan:
        assert len(set(seeds)) == len(seeds), f"duplicate seed inside {split}"
        for s in seeds:
            assert s not in seen, f"seed {s} in both {seen[s]} and {split}"
            seen[s] = split
    return len(seen)


def run_path(out_dir, split, seed):
    return os.path.join(out_dir, "runs", split, f"run_{seed:03d}.h5")


def _run_generator(scene, seed, duration, out, settings, config, variant, python, log):
    """Run generate_dataset.py once, streaming its output (a notebook cell does not show
    a child's raw stdout otherwise). Returns the wall time in seconds."""
    cmd = [python, "-u", GENERATOR, "--config", config, "--scene", scene,
           "--seed", str(seed), "--duration-s", str(duration), "--out", out,
           "--variant", variant]
    for k, v in settings.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    log(">> " + " ".join(cmd[2:]))
    t0 = time.time()
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as p:
        for line in p.stdout:
            log("   " + line.rstrip())
    if p.returncode:
        raise subprocess.CalledProcessError(p.returncode, cmd)
    return time.time() - t0


def gpu_visible():
    """True if nvidia-smi lists at least one GPU."""
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    except FileNotFoundError:
        return False
    return r.returncode == 0 and "GPU" in r.stdout


def status(out_dir, plan=PLAN, log=print):
    """Done / remaining runs per split (for spreading the plan over several sessions)."""
    remaining = []
    for split, scene, seeds in plan:
        todo = [s for s in seeds if not os.path.exists(run_path(out_dir, split, s))]
        remaining += [(split, scene, s) for s in todo]
        log(f"  {split:12s} {len(seeds) - len(todo):2d}/{len(seeds)} done"
            + (f"  (todo: seeds {todo})" if todo else ""))
    return remaining


def benchmark(out_dir=None, plan=PLAN, duration=2.0, full_duration=DURATION,
              settings=SETTINGS, config=CONFIG, variant="auto",
              tmp_dir="/tmp/beamslice_runs", python=sys.executable, log=print):
    """One short canyon run -> steady ms/step, per-run overhead, projected plan hours.

    With out_dir, the projection also covers only the runs still missing there.
    """
    import h5py
    os.makedirs(tmp_dir, exist_ok=True)
    out = os.path.join(tmp_dir, "benchmark.h5")
    wall = _run_generator("simple_street_canyon", BENCH_SEED, duration, out, settings,
                          config, variant, python, log)
    with h5py.File(out, "r") as h:
        used = str(h.attrs["mitsuba_variant"])
        steady_ms = float(h.attrs["ms_per_step_steady"])
    os.remove(out)
    gpu = gpu_visible()
    if gpu and not used.startswith("cuda"):
        raise RuntimeError(f"a GPU is visible but the run used {used}: CUDA failed to "
                           "initialise (see the generator output above)")
    steps = int(round(duration * 1000 / DT_MS))
    overhead = max(0.0, wall - steps * steady_ms / 1000)   # scene load, JIT, HDF5 write
    full_steps = int(round(full_duration * 1000 / DT_MS))

    def hours(runs):
        return sum(full_steps * steady_ms / 1000 * SCENE_COST[sc] + overhead
                   for _, sc, _ in runs) / 3600

    all_runs = [(sp, sc, s) for sp, sc, seeds in plan for s in seeds]
    log(f"\nvariant {used} ({'GPU' if used.startswith('cuda') else 'CPU'}; "
        f"GPU visible: {gpu})")
    log(f"steady {steady_ms:.1f} ms/step (canyon, {settings['n_ue']} UEs), "
        f"per-run overhead {overhead:.0f} s")
    log(f"projected: full plan {len(all_runs)} runs x {full_duration:.0f} s = "
        f"{hours(all_runs):.1f} h  (etoile/cars scaled by the CPU-measured cost ratios)")
    for split, scene, seeds in plan:
        log(f"  {split:12s} {len(seeds):2d} runs  "
            f"{hours([(split, scene, s) for s in seeds]):.2f} h")
    result = dict(variant=used, steady_ms=steady_ms, overhead_s=overhead,
                  total_h=hours(all_runs))
    if out_dir:
        rem = [r for r in all_runs if not os.path.exists(run_path(out_dir, r[0], r[2]))]
        result["remaining_h"] = hours(rem)
        log(f"remaining in {out_dir}: {len(rem)} runs, {result['remaining_h']:.1f} h")
    return result


def generate(out_dir, plan=PLAN, duration=DURATION, settings=SETTINGS, config=CONFIG,
             tmp_dir="/tmp/beamslice_runs", variant="auto", python=sys.executable,
             log=print):
    """Generate every missing run; each lands in out_dir as soon as it is done."""
    check_disjoint(plan)
    os.makedirs(tmp_dir, exist_ok=True)
    for split, scene, seeds in plan:
        for seed in seeds:
            final = run_path(out_dir, split, seed)
            if os.path.exists(final):
                log(f"skip  {split}/run_{seed:03d} (exists)")
                continue
            os.makedirs(os.path.dirname(final), exist_ok=True)
            tmp = os.path.join(tmp_dir, f"{split}_run_{seed:03d}.h5")
            t0 = time.time()
            _run_generator(scene, seed, duration, tmp, settings, config, variant,
                           python, log)
            shutil.copyfile(tmp, final + ".part")
            os.replace(final + ".part", final)          # atomic: run is now "done"
            os.remove(tmp)
            log(f"   saved {final}  ({time.time() - t0:.0f} s)")


def merge_splits(out_dir, plan=PLAN, log=print):
    """(Re)build <split>.h5 from runs/<split>/*.h5; only complete splits are merged."""
    import h5py
    for split, _, seeds in plan:
        paths = [run_path(out_dir, split, s) for s in seeds]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            log(f"merge {split}: {len(missing)} run(s) missing, skipped")
            continue
        dst_path = os.path.join(out_dir, f"{split}.h5")
        part = dst_path + ".part"
        with h5py.File(part, "w") as dst:
            for seed, p in zip(seeds, paths):
                with h5py.File(p, "r") as src:
                    if not dst.attrs:
                        dst.attrs.update(dict(src.attrs))
                    src.copy("run_000", dst, name=f"run_{seed:03d}")
        os.replace(part, dst_path)
        log(f"merge {split}: {len(seeds)} runs -> {dst_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--duration", type=float, default=DURATION)
    ap.add_argument("--seeds-per-split", type=int, default=None,
                    help="dry run: only the first N seeds of each split")
    ap.add_argument("--tmp-dir", default="/tmp/beamslice_runs")
    ap.add_argument("--variant", choices=["auto", "cuda", "llvm"], default="auto")
    ap.add_argument("--benchmark", action="store_true",
                    help="only run the 2 s benchmark and print the projection")
    args = ap.parse_args()
    plan = PLAN if args.seeds_per_split is None else \
        [(sp, sc, se[: args.seeds_per_split]) for sp, sc, se in PLAN]
    n = check_disjoint(PLAN)
    assert BENCH_SEED not in {s for _, _, seeds in PLAN for s in seeds}
    print(f"plan: {n} runs total, seeds disjoint across splits: OK")
    if args.benchmark:
        benchmark(args.out_dir, PLAN, variant=args.variant, tmp_dir=args.tmp_dir)
        return
    generate(args.out_dir, plan, args.duration, tmp_dir=args.tmp_dir, variant=args.variant)
    status(args.out_dir, plan)
    merge_splits(args.out_dir, plan)


if __name__ == "__main__":
    main()
