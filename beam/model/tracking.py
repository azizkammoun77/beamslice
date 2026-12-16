#!/usr/bin/env python3
"""MLflow tracking for Phase 1.4: one experiment, local file store.

Store: $MLFLOW_TRACKING_URI if set, else /kaggle/working/mlruns on Kaggle, else
<repo>/mlruns (gitignored). MLflow 3 keeps the file store in maintenance mode and refuses
it unless MLFLOW_ALLOW_FILE_STORE=true, which this module sets; the file store is kept on
purpose: a Kaggle store merges into the local one by copying run directories (`merge`).
Set BEAMSLICE_MLFLOW=0 to switch tracking off (or run without mlflow installed).

Runs: one per neural seed (stage2.py: per-epoch curves, best checkpoint + config);
one per baseline / LightGBM model (stage1.py, lgb_reference.py: metrics are the mean over
seeds, `<metric>_std` the std). Metric keys: <split>/h<ms>/<metric>.
Tags: stage (1/2), inputs (relative/absolute/rule), train_data (canyon/canyon+gen),
pretrained (yes/no), model, source.

  python beam/model/tracking.py backfill          # log stage1.json + stage2_lgb_reference*.json
  python beam/model/tracking.py merge KAGGLE_MLRUNS  # copy Kaggle runs into the local store
  MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns
"""
import contextlib
import json
import os
import shutil
import subprocess
import sys

os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

EXPERIMENT = "beamslice-phase1.4"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
KEY = {  # metric name -> path in a metrics.evaluate() result
    "onset_pr_auc": ("blockage", "onset", "pr_auc"),
    "onset_norm_ap": ("blockage", "onset", "norm_ap"),
    "onset_roc_auc": ("blockage", "onset", "roc_auc"),
    "onset_f1": ("blockage", "onset", "f1"),
    "event_recall": ("events", "event_recall"),
    "false_alarms_per_min": ("events", "false_alarms_per_min"),
    "beam_top1": ("beam", "top1"),
    "beam_top3": ("beam", "top3"),
    "beam_snr_loss_db": ("beam", "snr_loss_db"),
    "serving_snr_mae_db": ("serving_snr_mae_db",),
    "best_snr_mae_db": ("best_snr_mae_db",),
}


def tracking_dir():
    if os.environ.get("MLFLOW_TRACKING_URI"):
        return os.environ["MLFLOW_TRACKING_URI"]
    if os.path.isdir("/kaggle/working"):
        return "/kaggle/working/mlruns"
    return os.path.join(REPO, "mlruns")


def _uri(d):
    return d if "://" in d else "file://" + os.path.abspath(d)


def enabled():
    if os.environ.get("BEAMSLICE_MLFLOW", "1") == "0":
        return False
    try:
        import mlflow  # noqa: F401
        return True
    except ImportError:
        return False


def git_commit():
    try:
        h = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:   # Kaggle copy without .git
        return os.environ.get("BEAMSLICE_COMMIT", "unknown")


def train_data(train_splits):
    return "canyon+gen" if "train_gen" in train_splits else "canyon"


def flat_params(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat_params(v, f"{pre}{k}."))
        else:
            s = json.dumps(v) if isinstance(v, (list, tuple)) else str(v)
            out[pre + k] = s[:6000]
    return out


def ensure_experiment():
    """Create the experiment once, before parallel workers start (avoids a create race)."""
    if not enabled():
        return None
    import mlflow
    mlflow.set_tracking_uri(_uri(tracking_dir()))
    return mlflow.set_experiment(EXPERIMENT).experiment_id


@contextlib.contextmanager
def run(name, tags, params):
    """Context manager yielding the mlflow module (None when tracking is off)."""
    if not enabled():
        yield None
        return
    import mlflow
    mlflow.set_tracking_uri(_uri(tracking_dir()))
    mlflow.set_experiment(EXPERIMENT)
    tags = {k: str(v) for k, v in dict(tags, git_commit=git_commit()).items()}
    with mlflow.start_run(run_name=name, tags=tags):
        mlflow.log_params(dict(flat_params(params), git_commit=tags["git_commit"]))
        yield mlflow


def _get(d, path):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return None
        d = d[p]
    return d


def result_metrics(res):
    """{split: {h: evaluate() result}} -> flat metric dict. Leaves may be floats or
    {'mean','std'} (mean over seeds, std logged as <metric>_std)."""
    out = {}
    for split, byh in res.items():
        for h, r in byh.items():
            for name, path in KEY.items():
                v = _get(r, path)
                if isinstance(v, dict) and "mean" in v:
                    out[f"{split}/h{h}/{name}"] = v["mean"]
                    out[f"{split}/h{h}/{name}_std"] = v["std"]
                elif v is not None:
                    out[f"{split}/h{h}/{name}"] = v
    return {k: float(v) for k, v in out.items() if v == v}       # drop NaN


def log_metrics(mlflow, metrics, step=None):
    if mlflow is not None and metrics:
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()}, step=step)


# --------------------------------------------------------------------------- #
# summary runs (baselines, LightGBM): one run per model, metrics = mean over seeds
# --------------------------------------------------------------------------- #
STAGE1_INPUTS = {"persistence": "rule", "obs_persistence": "rule", "slope_rule": "rule",
                 "last_sweep": "rule", "lightgbm": "absolute",
                 "lgb_all": "absolute", "lgb_relative_only": "relative"}


def _already_logged(source, model):
    import mlflow
    mlflow.set_tracking_uri(_uri(tracking_dir()))
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        return False
    df = mlflow.search_runs([exp.experiment_id],
                            filter_string=f"tags.source = '{source}' and tags.model = '{model}'")
    return len(df) > 0


def log_summary(source, results, meta, train_splits, skip_existing=False):
    """Log each model of a stage1-style result file {model: {split: {h: ...}}}."""
    if not enabled():
        return
    for model, res in results.items():
        if skip_existing and _already_logged(source, model):
            print(f"  {source} {model}: already logged, skipped")
            continue
        tags = dict(stage=1, model=model, inputs=STAGE1_INPUTS.get(model, "absolute"),
                    train_data=train_data(train_splits), pretrained="no", source=source,
                    family="baseline" if STAGE1_INPUTS.get(model) == "rule" else "lightgbm")
        params = dict(model=model, train_splits=train_splits,
                      eval_splits=sorted(res), seeds=meta.get("seeds"),
                      choices={k: v for k, v in (meta.get("choices") or {}).items()
                               if "top_features" not in k})
        with run(f"{model} ({source})", tags, params) as mf:
            log_metrics(mf, result_metrics(res))
        print(f"  {source} {model}: logged")


def backfill(out_dir):
    p = os.path.join(out_dir, "stage1.json")
    if os.path.exists(p):
        d = json.load(open(p))
        log_summary("stage1.json", d["results"], d["meta"], ["train"], skip_existing=True)
    for f in sorted(os.listdir(out_dir)):
        if f.startswith("stage2_lgb_reference") and f.endswith(".json"):
            d = json.load(open(os.path.join(out_dir, f)))
            # lgb_reference.py default seeds (stage1.SEEDS); the file does not store them
            log_summary(f, d["results"], dict(seeds=[0, 1, 2]), d["train"], skip_existing=True)


# --------------------------------------------------------------------------- #
# merge a downloaded store (e.g. Kaggle's /kaggle/working/mlruns) into the local one
# --------------------------------------------------------------------------- #
def _read_meta(p):
    import yaml
    return yaml.safe_load(open(p))


def _write_meta(p, m):
    import yaml
    yaml.safe_dump(m, open(p, "w"), default_flow_style=False)


def merge(src, dst=None):
    """Copy every run of EXPERIMENT in `src` into the same-named experiment in `dst`,
    rewriting experiment_id and artifact paths. Runs already present are skipped."""
    import mlflow
    dst = dst or tracking_dir()
    mlflow.set_tracking_uri(_uri(dst))
    exp = mlflow.get_experiment_by_name(EXPERIMENT) or mlflow.get_experiment(
        mlflow.create_experiment(EXPERIMENT))
    dst_exp = os.path.join(os.path.abspath(dst), exp.experiment_id)
    n_new = n_skip = 0
    for e in os.listdir(src):
        mp = os.path.join(src, e, "meta.yaml")
        if not os.path.isfile(mp) or _read_meta(mp).get("name") != EXPERIMENT:
            continue
        for r in os.listdir(os.path.join(src, e)):
            rp = os.path.join(src, e, r, "meta.yaml")
            if not os.path.isfile(rp):
                continue
            target = os.path.join(dst_exp, r)
            if os.path.exists(target):
                n_skip += 1
                continue
            shutil.copytree(os.path.join(src, e, r), target)
            m = _read_meta(os.path.join(target, "meta.yaml"))
            m["experiment_id"] = exp.experiment_id
            m["artifact_uri"] = "file://" + os.path.join(target, "artifacts")
            _write_meta(os.path.join(target, "meta.yaml"), m)
            n_new += 1
    print(f"merged {n_new} runs into {dst} (experiment {exp.experiment_id}), {n_skip} already there")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backfill")
    b.add_argument("--out", default=os.path.join(REPO, "experiments", "results", "phase1_4"))
    m = sub.add_parser("merge")
    m.add_argument("src")
    m.add_argument("--dst", default=None)
    a = ap.parse_args()
    if a.cmd == "backfill":
        backfill(a.out)
    else:
        merge(a.src, a.dst)
    sys.exit(0)
