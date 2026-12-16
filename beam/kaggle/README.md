# Kaggle: generate phase-1 splits (GPU, headless)

`generate_remaining.ipynb` runs the same code as the Colab notebook
(`beam/colab/run_plan.py`: same plan, settings, seeds and file names) and is meant to run
**headless** with *Save & Run All*. Default: the procedural multi-scene splits
(docs/phase1-data.md §10), `train_gen` (20 generated street canyons × 2 runs, seeds
600–639) and `val_gen` (5 other generated canyons × 2 runs, seeds 700–709). The scenes
are built from their scene seed inside the session. The other 31 runs are already
generated (train on Colab; val, test_seen, test_cars, test_etoile on Kaggle version 1;
val_shift, test_etoile_final on version 2).

## Steps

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

## Merge locally (Drive + Kaggle)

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
