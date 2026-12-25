"""Run specification shared by the stage-2 scripts: split names, data root, the stage2.py
command line and its run tag. Standard library only, so the Kaggle notebook and
train_queue.py can parse specs and find result files without importing numpy, scipy,
sklearn or torch (no mixing with a kernel's preinstalled packages).

data.py, seq.py, stage1.py and stage2.py re-export these names.
"""
import argparse
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "experiments", "results", "phase1_4")
DEFAULT_ROOT = os.environ.get("BEAMSLICE_DATA") or os.path.join(
    HERE, "..", "..", "data", "raw", "beam", "full")   # Kaggle: BEAMSLICE_DATA

# stage 2 (docs/phase1-model.md §4-5): training = train (+ train_gen once generated),
# model selection = val + val_shift (+ val_gen once generated), test_etoile reported as
# "seen during development", test_etoile_final evaluated once at the very end
TRAIN_SPLITS = ["train", "train_gen"]
# opt-in only (--train-splits ... train_gen2, tag suffix _gen40): 20 more procedural training
# scenes added 2026-12-25 to retrain the frozen recipe (docs/phase1-model.md §7.28); the
# default training data, and so every earlier tag, is unchanged
EXTRA_TRAIN_SPLITS = ["train_gen2"]
ALL_TRAIN_SPLITS = TRAIN_SPLITS + EXTRA_TRAIN_SPLITS
SELECT_SPLITS = ["val", "val_gen", "val_shift"]
DEV_TEST_SPLITS = ["test_seen", "test_cars", "test_etoile"]
FINAL_SPLIT = "test_etoile_final"

AUG_PARTS = ("noise", "offset", "stretch", "drop")

# Selection rule: how the per-split scores (onset normalized AP, mean over horizons) of the
# selection splits combine into one score, for early stopping and model selection.
#   geometric: geometric mean, each split floored at GEO_FLOOR -- the corrected rule,
#              declared 2026-12-22 after the train_gen ablation (docs/phase1-model.md §7.8)
#   mean:      arithmetic mean -- the pre-registered rule (§5), val-dominated
SELECT_RULES = ("geometric", "mean")
SELECT_RULE = "geometric"
GEO_FLOOR = 1e-3
SELECT_RULE_TEXT = {
    "geometric": "geometric mean over selection splits of the onset normalized AP "
                 f"(mean over horizons), each floored at {GEO_FLOOR:g}",
    "mean": "mean onset normalized AP over selection splits and horizons"}


def combine(per_split, rule=SELECT_RULE):
    """One selection score from {split: score}. NaN splits (no positives) are skipped."""
    v = [x for x in per_split.values() if x == x]
    if not v:
        return float("nan")
    if rule == "mean":
        return sum(v) / len(v)
    if rule == "geometric":
        return math.exp(sum(math.log(max(x, GEO_FLOOR)) for x in v) / len(v))
    raise ValueError(rule)


BATCH = 512
MAX_EPOCHS, PATIENCE = 100, 8          # early stopping on the selection score


def data_root():
    return os.environ.get("BEAMSLICE_DATA") or DEFAULT_ROOT


def available(names, root=None):
    """The splits of `names` whose merged file exists (train_gen / val_gen arrive later)."""
    root = root or data_root()
    return [n for n in names if os.path.isfile(os.path.join(root, f"{n}.h5"))]


def train_splits(requested=None):
    """The training splits used: the requested ones (all must exist) or all available."""
    if requested:
        missing = [n for n in requested if n not in available(requested)]
        if missing:
            raise FileNotFoundError(f"requested training splits not in {data_root()}: {missing}")
        return list(requested)
    return available(TRAIN_SPLITS)


def train_suffix(requested=None):
    """Run-tag suffix of the training data: _gen40 (train + train_gen + train_gen2), _gen
    (train + train_gen), _canyon (train_gen available but left out: the ablation), ''
    (before train_gen existed)."""
    used = train_splits(requested)
    if "train_gen2" in used:
        assert "train_gen" in used, "train_gen2 only together with train_gen"
        return "_gen40"
    if "train_gen" in used:
        return "_gen"
    return "_canyon" if available(["train_gen"]) else ""


def parse(argv=None):
    """Arguments, augmentation parts switched off, and the run tag (also used by
    train_queue.py to find a job's result files, without importing torch)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["gru", "tcn", "cnngru", "transformer", "tcnx"],
                    help="tcnx: TCN per UE + attention across the UEs of a run at the same t")
    ap.add_argument("--absolute", action="store_true", help="ablation: add absolute SNR inputs")
    ap.add_argument("--no-aug", action="store_true", help="ablation: no augmentation")
    ap.add_argument("--pretrain", type=int, default=0, help="next-sweep pretraining epochs")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--aug-off", default="", help="comma list of augmentation parts to switch "
                    f"off: {','.join(AUG_PARTS)}")
    ap.add_argument("--loss-w", type=float, nargs=3, default=None, metavar=("DROP", "BEAM", "SNR"))
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--no-eval", action="store_true",
                    help="diagnostic: selection scores per epoch only, no stride-1 evaluation")
    ap.add_argument("--quick", action="store_true", help="1 run per split, 1 seed, 2 epochs")
    ap.add_argument("--runs", type=int, default=None,
                    help="reduced data: the first N runs of every split, normal early stopping "
                         "(a learning check on CPU; tag suffix _r<N>)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--train-splits", nargs="+", default=None, choices=ALL_TRAIN_SPLITS,
                    help="ablation: train on these splits only (default: all available "
                         "of TRAIN_SPLITS); selection and evaluation splits are unchanged")
    ap.add_argument("--target", default="exact", choices=["exact", "window"],
                    help="drop target: exact = in drop at t+h (default); window = a drop onset "
                         "in (t, t+h], with --tol steps of ignored band around it")
    ap.add_argument("--tol", type=int, default=0, choices=[0, 1, 2],
                    help="--target window: onsets within this many steps outside the window "
                         "are ignored in training")
    ap.add_argument("--hand", default=None, choices=["abs", "all"],
                    help="hybrid: the stage-1 hand-crafted features (absolute ones, or all 62) as "
                         "extra per-step inputs, un-augmented (tag suffix _hand<set>)")
    ap.add_argument("--select-rule", default=SELECT_RULE, choices=SELECT_RULES,
                    help="early stopping / selection rule (default: the corrected geometric "
                         "mean; 'mean' = the pre-registered rule of the first stage-2 round)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--resume", action="store_true",
                    help="skip seeds whose result file (OUT/seeds/) already exists")
    ap.add_argument("--deadline", type=float, default=None,
                    help="unix time: no new epoch that would end after it (Kaggle budget)")
    ap.add_argument("--aggregate", action="store_true",
                    help="only merge the per-seed result files into stage2_<tag>.json/.csv")
    a = ap.parse_args(argv)
    if a.quick:
        a.epochs = min(a.epochs, 2)
        if not a.aggregate:
            a.seeds = a.seeds[:1]
    aug_off = tuple(x for x in a.aug_off.split(",") if x)
    assert all(x in AUG_PARTS for x in aug_off), aug_off
    tag = a.tag or (f"{a.model}{'_abs' if a.absolute else ''}{'_noaug' if a.no_aug else ''}"
                    f"{'_off-' + '-'.join(aug_off) if aug_off else ''}"
                    f"{'_w' + '-'.join(f'{w:g}' for w in a.loss_w) if a.loss_w else ''}"
                    f"{f'_pre{a.pretrain}' if a.pretrain else ''}"
                    f"{f'_b{a.batch}' if a.batch != 512 else ''}{'_quick' if a.quick else ''}"
                    f"{f'_r{a.runs}' if a.runs and not a.quick else ''}"
                    f"{f'_win{a.tol}' if a.target == 'window' else ''}"
                    f"{f'_hand{a.hand}' if a.hand else ''}"
                    f"{train_suffix(a.train_splits)}"
                    f"{'_geo' if a.select_rule == 'geometric' else ''}")
    return a, aug_off, tag


def tag_of(spec):
    """Run tag of a stage2.py argument string, e.g. 'tcn --pretrain 3'."""
    import shlex
    argv = shlex.split(spec)
    if "--model" not in argv:
        argv = ["--model", *argv]
    return parse(argv)[2]
