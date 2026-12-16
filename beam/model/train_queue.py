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

Used by beam/kaggle/train_models.ipynb; works locally (1 CPU worker):
  python beam/model/train_queue.py --specs "tcn" "gru" "cnngru" --seeds 0 1 2 \\
      --out experiments/results/phase1_4 --budget-h 11 [--workers N] [--lgb]
"""
import argparse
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


def tag_of(spec):
    sys.path.insert(0, HERE)
    import stage2
    return stage2.parse(shlex.split(spec))[2]


def seed_done(out, spec, seed):
    return os.path.exists(os.path.join(out, "seeds", f"stage2_{tag_of(spec)}_seed{seed}.json"))


def stream(proc, prefix, logf):
    for ln in proc.stdout:
        line = f"{prefix}{ln}"
        sys.stdout.write(line)
        sys.stdout.flush()
        if logf:
            logf.write(line)
            logf.flush()


def run_queue(specs, seeds, out, budget_h, workers=None, lgb=False, cpu_threads=None,
              t_start=None, log_path=None):
    """Returns {"done": [...], "failed": [...], "skipped": [...], "not_started": [...]}."""
    t_start = t_start or time.time()
    specs = [s if "--model" in s else f"--model {s}" for s in specs]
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
            print(f"[w{i}] start: {spec} seed {seed}", flush=True)
            t0 = time.time()
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            stream(p, f"[w{i}] ", logf)
            rc = p.wait()
            ok = rc == 0 and seed_done(out, spec, seed)
            with lock:
                res["done" if ok else "failed"].append((spec, seed))
            print(f"[w{i}] {'done' if ok else f'FAILED (rc {rc})'}: {spec} seed {seed} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    if lgb:
        def lgb_job():
            env = dict(os.environ, BEAMSLICE_THREADS=str(cpu_threads or 2), CUDA_VISIBLE_DEVICES="")
            cmd = [sys.executable, "-u", os.path.join(HERE, "lgb_reference.py"), "--out", out]
            print("[lgb] start: LightGBM reference", flush=True)
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, bufsize=1)
            stream(p, "[lgb] ", logf)
            rc = p.wait()
            with lock:
                res["done" if rc == 0 else "failed"].append(("lgb_reference", None))
            print(f"[lgb] {'done' if rc == 0 else f'FAILED (rc {rc})'}", flush=True)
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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--specs", nargs="+", required=True,
                    help='stage2.py arguments per model, e.g. "tcn" "tcn --pretrain 3"; '
                         '"--model" is added if missing')
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-h", type=float, default=11.0)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--lgb", action="store_true", help="also run the LightGBM reference (CPU)")
    ap.add_argument("--cpu-threads", type=int, default=None)
    a = ap.parse_args(argv)
    r = run_queue(a.specs, a.seeds, a.out, a.budget_h, a.workers, a.lgb, a.cpu_threads)
    print({k: len(v) for k, v in r.items()})
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
