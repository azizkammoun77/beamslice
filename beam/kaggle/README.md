# Kaggle notebooks (GPU, headless)

- `generate_remaining.ipynb`: generate phase-1 splits (below).
- `train_models.ipynb`: train the stage-2 models ([Train the stage-2 models](#train-the-stage-2-models-train_modelsipynb)).

## Generate phase-1 splits

`generate_remaining.ipynb` runs the same code as the Colab notebook
(`beam/colab/run_plan.py`: same plan, settings, seeds and file names) and is meant to run
**headless** with *Save & Run All*. Default: the procedural multi-scene splits
(docs/phase1-data.md §10), `train_gen` (20 generated street canyons × 2 runs, seeds
600–639) and `val_gen` (5 other generated canyons × 2 runs, seeds 700–709). The scenes
are built from their scene seed inside the session. The other 31 runs are already
generated (train on Colab; val, test_seen, test_cars, test_etoile on Kaggle version 1;
val_shift, test_etoile_final on version 2).

### Steps

1. **kaggle.com → Create → New Notebook → File → Import Notebook**, and give it
   `https://github.com/azizkammoun77/beamslice/blob/main/beam/kaggle/generate_remaining.ipynb`
   (or upload the file).
2. Right panel, **Session options**:
   - **Accelerator: GPU T4 x2** (both are used: one generator process per GPU),
   - **Internet: On** (needs a phone-verified account; used for `git clone` + `pip`).
3. Optional: in the first code cell, edit `SPLITS` (default `['train_gen', 'val_gen']`),
   `TIME_BUDGET_H` (default 11 h; Kaggle stops a session at 12 h) or `WORKERS`
   (default: one per GPU).
4. Optional, to resume after an incomplete version: **Add Input → Your Work → Notebooks**
   → this notebook's previous version. Runs found there are skipped.
5. **Save Version → Save & Run All (Commit) → Save**. It runs in the background; you can
   close the tab. Each run logs `mitsuba variant: cuda_ad_mono_polarized (GPU)` and its
   `steady … ms/step`; with two workers the lines are prefixed `[w0]` / `[w1]`. Section 4 stops the version if CUDA is not usable.
6. When the version is done, open it (**Your Work → the notebook → Versions**). The log
   ends with the data sanity check (PASS/FAIL per file) and `status` per split. The
   version is marked failed if a run or the check failed.
7. **Output** tab → download `datasets/` (or *Download All*). Files are
   `datasets/runs/<split>/run_<seed>.h5`, with the same names as on Drive.
8. If `status` shows missing runs (time budget reached), repeat from step 4 with the last
   version attached as input. Each version only generates what is still missing.

### Merge locally (Drive + Kaggle)

Unzip the Drive folder (`MyDrive/beamslice/datasets`) and the Kaggle output(s) anywhere,
then build the split files from all of them (`--splits` restricts the merge, e.g. to the
new splits without rebuilding the first five). Runs are found at any folder depth,
and each run's seed and scene are checked against the plan:

```bash
python beam/colab/run_plan.py --out-dir data/raw/beam/full \
    --merge-from ~/Downloads/drive_datasets ~/Downloads/kaggle_v1 [~/Downloads/kaggle_v2 ...]
python beam/tests/preflight_data.py data/raw/beam/full/*.h5
# only the procedural splits:
python beam/colab/run_plan.py --out-dir data/raw/beam/full \
    --splits train_gen val_gen --merge-from ~/Downloads/kaggle_v3
```

A merged `train_gen.h5` / `val_gen.h5` mixes scenes: its file attr `scene` reads
`procedural (see run attrs)`, and each `run_<seed>` group carries its own `scene`,
`tx_pos` and `scene_params` (the full JSON of the generated street).

Only complete splits are merged. If a run exists in several folders, the first folder
given wins, and this is reported.

## Train the stage-2 models (`train_models.ipynb`)

Runs `beam/model/train_queue.py`: `SPECS` × `SEEDS` (default `tcn`, `gru`, `cnngru` × 0, 1, 2),
one `stage2.py` process per (spec, seed) and one per GPU at a time (T4 x2: two at once).
Training rules are the local ones (docs/phase1-model.md §5): early stopping on the selection
score (≤ 100 epochs, patience 8), warm-up + ReduceLROnPlateau, best checkpoint kept. The
LightGBM reference on the same training splits runs on the CPU alongside
(`RUN_LGB_REFERENCE`). The torch device is detected automatically (`stage2.DEVICE`: GPU if
there is one, else CPU); batches are built on the GPU.

The pinned packages (`beam/requirements-model.txt`) are installed into a dedicated venv
(`/tmp/venv`) and every step (status, training queue, LightGBM, summary) runs as a
subprocess of the venv's python. The notebook kernel only uses the standard library, so
Kaggle's preinstalled numpy / scipy / sklearn / torch are never imported together with the
pinned versions (version 1 failed that way: pip upgraded scipy under an already-imported
one).

1. **Dataset** (once per data version): kaggle.com → Create → New Dataset, private, upload
   the merged split files from `data/raw/beam/full/`: `train.h5`, `train_gen.h5`, `val.h5`,
   `val_gen.h5`, `val_shift.h5`, `test_seen.h5`, `test_cars.h5`, `test_etoile.h5`.
   **Do not upload `test_etoile_final.h5`** (it is never loaded for training; keep it local
   until the final evaluation).
2. **Create → New Notebook → File → Import Notebook**:
   `https://github.com/azizkammoun77/beamslice/blob/main/beam/kaggle/train_models.ipynb`.
3. Session options: **Accelerator: GPU T4 x2**, **Internet: On**; **Add Input → Your
   Datasets** → the dataset from step 1.
4. Optional, first code cell: `SPECS` (e.g. `'tcn --pretrain 3'`, `'tcn --absolute'`,
   `'tcn --no-aug'`), `SEEDS`, `RUN_LGB_REFERENCE`, `TIME_BUDGET_H` (default 11 h),
   `TORCH_FROM_KAGGLE` (only if section 3 reports that the pinned torch 2.15.0 does not see
   the GPU: the venv then sees Kaggle's torch through `--system-site-packages`, the other
   pins still take precedence).
5. **Save Version → Save & Run All (Commit)**. Section 3 stops the version if torch has no
   CUDA. Each epoch logs its loss, selection score per split and duration (`[w0]`/`[w1]`).
6. When done, the log ends with the summary per spec (selection score, per split, best
   epochs, why each seed stopped). The version is marked failed if a job failed. Jobs not
   started for lack of time are listed: run a new version with this one attached as input
   (**Add Input → Your Work → Notebooks**); finished jobs are copied and skipped.
7. **Output** tab → *Download All*: `results/phase1_4/`, `mlruns/`, `train.log`.

Merge locally (tags of runs trained on train + train_gen end in `_gen`, so they do not
overwrite the canyon-only files):

```bash
cp -rn ~/Downloads/kaggle_train/results/phase1_4/. experiments/results/phase1_4/
~/venvs/ns3ml/bin/python beam/model/tracking.py merge ~/Downloads/kaggle_train/mlruns
MLFLOW_ALLOW_FILE_STORE=true ~/venvs/ns3ml/bin/mlflow ui --backend-store-uri ./mlruns
```
