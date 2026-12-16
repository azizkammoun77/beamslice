#!/usr/bin/env python3
"""Full-dataset run plan + resumable generation (Colab and Kaggle notebooks).

Kept as a module so the Colab notebook (beam/colab/generate_full_dataset.ipynb), the
Kaggle notebook (beam/kaggle/generate_remaining.ipynb) and the local dry run execute the
same code:

    python beam/colab/run_plan.py --out-dir /tmp/dry --duration 2 --seeds-per-split 1
    # merge runs downloaded from several places (Drive, Kaggle) into split files:
    python beam/colab/run_plan.py --out-dir data/raw/beam/full \
        --merge-from ~/Downloads/drive_datasets ~/Downloads/kaggle_output

Layout under OUT_DIR (Google Drive on Colab):
    runs/<split>/run_<seed>.h5   one file per run, written as soon as the run is done
                                 (generated locally, copied to <name>.part, then
                                 atomically renamed, so a kill never leaves a partial
                                 file that a resume would mistake for a finished run)
    <split>.h5                   merged split file (one group run_<seed> per run),
                                 rebuilt from runs/ by merge_splits(); idempotent.
Re-running skips every run whose runs/<split>/run_<seed>.h5 already exists (in OUT_DIR or
in any extra root, e.g. an attached Kaggle input dataset), so the plan can be spread over
several sessions and platforms; status() shows what is done. With a deadline, generate()
does not start a run it cannot finish in time. Merging only happens for complete splits;
it searches every given root for <split>/run_<seed>.h5 (any depth) and checks each run's
seed/scene attrs against the plan.

GPU: each run picks the Mitsuba variant itself (generate_dataset.py --variant auto:
cuda_ad_mono_polarized if a GPU initialises, else llvm_ad_mono_polarized) and prints it;
benchmark() refuses to continue if a GPU is visible but the CUDA variant was not used.
"""
import argparse
import glob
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
# blockers): canyon ~549 ms, cars 616, etoile 804, munich 1099 (10 s run). Used only for
# the time projection and the time-budget check.
SCENE_COST = {"simple_street_canyon": 1.0, "simple_street_canyon_with_cars": 1.12,
              "etoile": 1.46, "munich": 2.0}
# Blocker/UE density from the local sweep (docs/phase1-data.md §4).
SETTINGS = dict(n_bus=6, n_truck=2, n_ue=8, n_ue_plus=6)

# (split, scene, seeds). Split by whole run / disjoint seeds, never by time step.
PLAN = [
    ("train",       "simple_street_canyon",           list(range(0, 10))),
    ("val",         "simple_street_canyon",           list(range(100, 103))),
    ("test_seen",   "simple_street_canyon",           list(range(200, 203))),
    ("test_cars",   "simple_street_canyon_with_cars", list(range(300, 303))),
    ("test_etoile", "etoile",                         list(range(400, 403))),  # seen in development
    # added after stage 1 (docs/phase1-model.md): munich is used only for model selection
    # under scene shift; 410-412 are the clean final etoile test, evaluated once
    ("val_shift",         "munich",                   list(range(500, 506))),
    ("test_etoile_final", "etoile",                   list(range(410, 413))),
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


def find_run(roots, split, seed):
    """All existing copies of a finished run under `roots` (in root order).

    Looks for <root>/runs/<split>/run_<seed>.h5 first, then <split>/run_<seed>.h5 at any
    depth (downloads and Kaggle input datasets may add or drop folder levels).
    """
    name = f"run_{seed:03d}.h5"
    found = []
    for root in roots:
        direct = run_path(root, split, seed)
        hits = [direct] if os.path.isfile(direct) else sorted(
            glob.glob(os.path.join(glob.escape(root), "**", split, name), recursive=True))
        found += [h for h in hits if h not in found]
    return found


def select_plan(splits=None, plan=PLAN):
    """The plan restricted to `splits` (names as in PLAN; None = all)."""
    if splits is None:
        return list(plan)
    known = [sp for sp, _, _ in plan]
    unknown = [s for s in splits if s not in known]
    assert not unknown, f"unknown split(s) {unknown}; known: {known}"
    return [e for e in plan if e[0] in splits]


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


def status(out_dir, plan=PLAN, extra_roots=(), log=print):
    """Done / remaining runs per split, looking in out_dir and extra_roots."""
    remaining = []
    for split, scene, seeds in plan:
        todo = [s for s in seeds if not find_run([out_dir, *extra_roots], split, s)]
        remaining += [(split, scene, s) for s in todo]
        log(f"  {split:18s} {len(seeds) - len(todo):2d}/{len(seeds)} done"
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
        log(f"  {split:18s} {len(seeds):2d} runs  "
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
             skip_roots=(), deadline=None, log=print):
    """Generate every missing run; each lands in out_dir as soon as it is done.

    skip_roots: extra places where finished runs may already exist (not written to).
    deadline: epoch seconds; a run is not started if 1.25x the slowest run so far (scaled
    by SCENE_COST) would end after it. Returns 'done' or 'stopped (deadline)'.
    """
    check_disjoint(plan)
    os.makedirs(tmp_dir, exist_ok=True)
    per_unit = None                     # slowest seconds per unit of SCENE_COST so far
    for split, scene, seeds in plan:
        for seed in seeds:
            have = find_run([out_dir, *skip_roots], split, seed)
            if have:
                log(f"skip  {split}/run_{seed:03d} (exists: {have[0]})")
                continue
            if deadline is not None and per_unit is not None:
                need = 1.25 * per_unit * SCENE_COST[scene]
                if time.time() + need > deadline:
                    log(f"stop  {split}/run_{seed:03d} not started: needs ~{need / 60:.0f} min,"
                        f" {max(0, deadline - time.time()) / 60:.0f} min left in the budget")
                    return "stopped (deadline)"
            final = run_path(out_dir, split, seed)
            os.makedirs(os.path.dirname(final), exist_ok=True)
            tmp = os.path.join(tmp_dir, f"{split}_run_{seed:03d}.h5")
            t0 = time.time()
            _run_generator(scene, seed, duration, tmp, settings, config, variant,
                           python, log)
            shutil.copyfile(tmp, final + ".part")
            os.replace(final + ".part", final)          # atomic: run is now "done"
            os.remove(tmp)
            took = time.time() - t0
            per_unit = max(per_unit or 0.0, took / SCENE_COST[scene])
            log(f"   saved {final}  ({took:.0f} s)")
    return "done"


def merge_splits(out_dir, plan=PLAN, roots=None, log=print):
    """(Re)build out_dir/<split>.h5 for every complete split.

    Runs are looked up in `roots` (default: [out_dir]) with find_run, so runs downloaded
    from Drive and from Kaggle can be merged together. If a run exists in several roots,
    the first root wins (reported). Each run's seed and scene attrs must match the plan.
    Returns the list of merged split files.
    """
    import h5py
    roots = [out_dir] if roots is None else list(roots)
    merged = []
    for split, scene, seeds in plan:
        found = {s: find_run(roots, split, s) for s in seeds}
        missing = [s for s, f in found.items() if not f]
        if missing:
            log(f"merge {split}: missing seeds {missing}, skipped")
            continue
        for s, f in found.items():
            if len(f) > 1:
                log(f"merge {split}: run_{s:03d} in {len(f)} places, using {f[0]}")
        os.makedirs(out_dir, exist_ok=True)
        dst_path = os.path.join(out_dir, f"{split}.h5")
        part = dst_path + ".part"
        with h5py.File(part, "w") as dst:
            for seed in seeds:
                with h5py.File(found[seed][0], "r") as src:
                    got = (int(src["run_000"].attrs["seed"]), str(src.attrs["scene"]))
                    if got != (seed, scene):
                        dst.close()
                        os.remove(part)
                        raise ValueError(f"{found[seed][0]}: seed/scene {got} != plan "
                                         f"{(seed, scene)}")
                    if not dst.attrs:
                        dst.attrs.update(dict(src.attrs))
                    src.copy("run_000", dst, name=f"run_{seed:03d}")
        os.replace(part, dst_path)
        merged.append(dst_path)
        log(f"merge {split}: {len(seeds)} runs -> {dst_path}")
    return merged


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
    ap.add_argument("--splits", nargs="+", default=None, help="only these splits")
    ap.add_argument("--merge-from", nargs="+", default=None, metavar="DIR",
                    help="only merge: build OUT_DIR/<split>.h5 from runs found in DIRs")
    args = ap.parse_args()
    plan = select_plan(args.splits)
    if args.seeds_per_split is not None:
        plan = [(sp, sc, se[: args.seeds_per_split]) for sp, sc, se in plan]
    n = check_disjoint(PLAN)
    assert BENCH_SEED not in {s for _, _, seeds in PLAN for s in seeds}
    print(f"plan: {n} runs total, seeds disjoint across splits: OK")
    if args.merge_from:
        roots = [os.path.expanduser(d) for d in args.merge_from]
        status(args.out_dir, plan, extra_roots=roots)
        merge_splits(args.out_dir, plan, roots=roots)
        return
    if args.benchmark:
        benchmark(args.out_dir, PLAN, variant=args.variant, tmp_dir=args.tmp_dir)
        return
    generate(args.out_dir, plan, args.duration, tmp_dir=args.tmp_dir, variant=args.variant)
    status(args.out_dir, plan)
    merge_splits(args.out_dir, plan)


if __name__ == "__main__":
    main()
