#!/usr/bin/env python3
"""Stage-2 training queue: model specs x seeds, one worker per GPU, time budget, resumable.

Each job is one `stage2.py <spec> --seeds <k> --resume --deadline <t>` process (its own
MLflow run). Workers pull jobs seed-major (every spec's seed 0 first, then seed 1, ...),
so a budget cut leaves every spec with its first seeds. A job whose result file
(OUT/seeds/stage2_<tag>_seed<k>.json) exists is skipped; stage2.py stops starting epochs
at the deadline (best checkpoint kept, run tagged stopped=deadline), and no job starts
when less than MIN_START_MIN remain. At the end every spec is aggregated over the seeds
found (stage2_<tag>.json/.csv). Optional: the LightGBM reference (lgb_reference.py) on
the CPU, alongside the GPU workers.

Imports only the standard library and runspec.py at module level (no numpy / scipy /
sklearn / torch): every step runs in its own fresh interpreter.

Used by beam/kaggle/train_models.ipynb (with the notebook's venv python); works locally:
  python beam/model/train_queue.py status  --specs tcn gru cnngru --seeds 0 1 2 --out DIR
  python beam/model/train_queue.py run     --specs tcn gru cnngru --seeds 0 1 2 --out DIR \\
      --budget-h 11 [--workers N] [--lgb] [--t-start UNIX] [--log FILE]
  python beam/model/train_queue.py summary --specs tcn gru cnngru --out DIR
"""
import argparse
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL_RESERVE_MIN = 25     # evaluation + aggregation after the last epoch
MIN_START_MIN = 30        # no new job with less than this left


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30)
        return sum(1 for ln in out.stdout.splitlines() if ln.startswith("GPU "))
    except Exception:
        return 0


sys.path.insert(0, HERE)
import runspec  # noqa: E402  (standard library only)

tag_of = runspec.tag_of
combine = runspec.combine


def seed_done(out, spec, seed):
    return os.path.exists(os.path.join(out, "seeds", f"stage2_{tag_of(spec)}_seed{seed}.json"))


_OUT = threading.Lock()


def say(msg, logf=None):
    """One whole line per write, so the worker threads' lines never interleave."""
    line = msg if msg.endswith("\n") else msg + "\n"
    with _OUT:
        sys.stdout.write(line)
        sys.stdout.flush()
        if logf:
            logf.write(line)
            logf.flush()


def stream(proc, prefix, logf):
    for ln in proc.stdout:
        say(f"{prefix}{ln}", logf)


def run_queue(specs, seeds, out, budget_h, workers=None, lgb=False, cpu_threads=None,
              t_start=None, log_path=None):
    """Returns {"done": [...], "failed": [...], "skipped": [...], "not_started": [...]}."""
    t_start = t_start or time.time()
    specs = norm_specs(specs)
    end = t_start + budget_h * 3600
    n_gpu = gpu_count()
    workers = workers or max(1, n_gpu)
    os.makedirs(out, exist_ok=True)
    sys.path.insert(0, HERE)
    import tracking
    tracking.ensure_experiment()
    jobs, skipped = queue.Queue(), []
    for seed in seeds:                       # seed-major
        for spec in specs:
            if seed_done(out, spec, seed):
                skipped.append((spec, seed))
            else:
                jobs.put((spec, seed))
    print(f"{jobs.qsize()} job(s) to run, {len(skipped)} already done; {workers} worker(s), "
          f"{n_gpu} GPU(s); budget ends in {(end - time.time()) / 3600:.2f} h", flush=True)
    res = dict(done=[], failed=[], skipped=skipped, not_started=[])
    lock = threading.Lock()
    logf = open(log_path, "a") if log_path else None

    def worker(i):
        env = dict(os.environ)
        if n_gpu:               # GPU job: the CPU only feeds the GPU (1 thread)
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
            env["BEAMSLICE_THREADS"] = str(cpu_threads or 1)
        elif cpu_threads:
            env["BEAMSLICE_THREADS"] = str(cpu_threads)
        while True:
            try:
                spec, seed = jobs.get_nowait()
            except queue.Empty:
                return
            if time.time() > end - MIN_START_MIN * 60:
                with lock:
                    res["not_started"].append((spec, seed))
                continue
            cmd = [sys.executable, "-u", os.path.join(HERE, "stage2.py"), *shlex.split(spec),
                   "--seeds", str(seed), "--resume", "--out", out,
                   "--deadline", str(end - EVAL_RESERVE_MIN * 60)]
            say(f"[w{i}] start: {spec} seed {seed}", logf)
            t0 = time.time()
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            stream(p, f"[w{i}] ", logf)
            rc = p.wait()
            ok = rc == 0 and seed_done(out, spec, seed)
            with lock:
                res["done" if ok else "failed"].append((spec, seed))
            say(f"[w{i}] {'done' if ok else f'FAILED (rc {rc})'}: {spec} seed {seed} "
                  f"({(time.time() - t0) / 60:.1f} min)", logf)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    if lgb:
        def lgb_job():
            env = dict(os.environ, BEAMSLICE_THREADS=str(cpu_threads or 2), CUDA_VISIBLE_DEVICES="")
            cmd = [sys.executable, "-u", os.path.join(HERE, "lgb_reference.py"), "--out", out]
            say("[lgb] start: LightGBM reference", logf)
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            stream(p, "[lgb] ", logf)
            rc = p.wait()
            with lock:
                res["done" if rc == 0 else "failed"].append(("lgb_reference", None))
            say(f"[lgb] {'done' if rc == 0 else f'FAILED (rc {rc})'}", logf)
        threads.append(threading.Thread(target=lgb_job))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for spec in specs:                       # aggregate over the seeds found
        subprocess.run([sys.executable, os.path.join(HERE, "stage2.py"), *shlex.split(spec),
                        "--seeds", *map(str, seeds), "--out", out, "--aggregate"])
    if logf:
        logf.close()
    return res


def norm_specs(specs):
    return [s if "--model" in s else f"--model {s}" for s in specs]


def lgb_file():
    """lgb_reference.py's output name for the current training splits."""
    return "stage2_lgb_reference" + (
        "_gen" if "train_gen" in runspec.available(runspec.TRAIN_SPLITS) else "") + ".json"


def lgb_done(out):
    return os.path.exists(os.path.join(out, lgb_file()))


def status(specs, seeds, out):
    root = runspec.data_root()
    print("data root:", root)
    for n in runspec.TRAIN_SPLITS + runspec.SELECT_SPLITS + runspec.DEV_TEST_SPLITS:
        p = os.path.join(root, f"{n}.h5")
        print(f"  {n:14s}", f"{os.path.getsize(p) / 1e6:7.1f} MB" if os.path.exists(p)
              else "missing")
    if runspec.available([runspec.FINAL_SPLIT]):
        print(f"  ({runspec.FINAL_SPLIT}.h5 is present but is never loaded here)")
    print("training splits:", runspec.available(runspec.TRAIN_SPLITS),
          "| selection:", runspec.available(runspec.SELECT_SPLITS))
    missing = [n for n in ("train", "val") if not runspec.available([n])]
    for s in norm_specs(specs):
        done = [k for k in seeds if seed_done(out, s, k)]
        print(f"  {s:34s} tag {tag_of(s):22s} seeds {seeds}, done {done}")
    print(f"LightGBM reference ({lgb_file()}):", "done" if lgb_done(out) else "to do")
    print("GPUs:", gpu_count())
    if missing:
        print("required splits missing:", missing)
        return 1
    return 0


def summary(specs, out):
    """Per spec, over the seeds found: the corrected selection score (geometric mean over
    the selection splits, docs/phase1-model.md §7.8), the pre-registered one (arithmetic
    mean, §5), and the per-split onset normalized AP (mean over horizons)."""
    def nap(R, n):
        v = [R[n][h]["blockage"]["onset"]["norm_ap"]["mean"] for h in R[n]]
        return sum(v) / len(v)
    for s in norm_specs(specs):
        tag = tag_of(s)
        p = os.path.join(out, f"stage2_{tag}.json")
        if not os.path.exists(p):
            print(f"{tag}: no result")
            continue
        d = json.load(open(p))
        R, meta = d["results"][tag], d["meta"]
        sel = [n for n in meta["select_splits"] if n in R]
        per = {n: nap(R, n) for n in sel}
        print(f"{tag:24s} seeds {meta['seeds']} (missing {meta['missing_seeds']}) | "
              f"select geo {combine(per, 'geometric'):.4f} mean {combine(per, 'mean'):.4f} | "
              + " ".join(f"{n} {nap(R, n):.3f}" for n in sel)
              + (f" | test_etoile (dev) {nap(R, 'test_etoile'):.3f}" if "test_etoile" in R else "")
              + f" | best epochs {[ps['best_epoch'] for ps in meta['per_seed']]}"
              + f" stopped {[ps['stopped'] for ps in meta['per_seed']]}")
    if lgb_done(out):
        print(lgb_file(), json.load(open(os.path.join(out, lgb_file()))).get("selection_score"))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "run", "summary"])
    ap.add_argument("--specs", nargs="+", required=True,
                    help='stage2.py arguments per model, e.g. "tcn" "tcn --pretrain 3"; '
                         '"--model" is added if missing')
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-h", type=float, default=11.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lgb", action="store_true", help="also run the LightGBM reference (CPU)")
    ap.add_argument("--cpu-threads", type=int, default=None)
    ap.add_argument("--t-start", type=float, default=None, help="unix time the budget counts from")
    ap.add_argument("--log", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "status":
        return status(a.specs, a.seeds, a.out)
    if a.cmd == "summary":
        return summary(a.specs, a.out)
    r = run_queue(a.specs, a.seeds, a.out, a.budget_h, a.workers, a.lgb and not lgb_done(a.out),
                  a.cpu_threads, a.t_start, a.log)
    print({k: len(v) for k, v in r.items()})
    if r["not_started"]:
        print("NOT STARTED (time budget):", r["not_started"],
              "-> run a new version with this output attached")
    if r["failed"]:
        print("FAILED:", r["failed"])
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
