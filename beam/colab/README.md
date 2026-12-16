# Colab: full dataset generation (GPU)

The phase-1 dataset (132k ray-trace calls, 22 runs × 60 s × 8 UEs) is ~22 CPU-hours on the
laptop; a Colab GPU is expected to be ~10–100× faster. This folder holds the notebook that does it; the laptop is only for the
pilot, debugging and sanity figures (see `docs/phase1-data.md` §8).

## Run it

1. Open `generate_full_dataset.ipynb` in Google Colab
   (File → Upload notebook, or open it from the GitHub repo).
2. **Runtime → Change runtime type → GPU** (a free T4 is enough).
3. Run the cells top to bottom. They:
   - check the GPU,
   - clone this repo (public — no token),
   - install `beam/requirements-sionna.txt` and assert sionna-rt 2.2.1 · mitsuba 3.9.1 ·
     drjit 1.5.0,
   - mount Google Drive and write the `.h5` files to
     `MyDrive/beamslice/datasets/`,
   - **benchmark** one 2 s run: prints the Mitsuba variant (CUDA on a GPU, else CPU),
     the ms/step and the projected hours for the full plan,
   - generate every run of `beam/colab/run_plan.py::PLAN` (each saved to Drive as soon as
     it is done) and run the data sanity check (`beam/tests/preflight_data.py`).

The same `beam/data/generate_dataset.py` runs unchanged: `--variant auto` (default) sets
Mitsuba to `cuda_ad_mono_polarized` when a GPU initialises, else `llvm_ad_mono_polarized`
(CPU), prints which one, and records it in the HDF5 attrs (`mitsuba_variant`).

## Settings

The plan, the density (`SETTINGS`: 6 bus + 2 truck, 8 UEs with 6 on the blockable +y
sidewalk) and `DURATION` (60 s) live in `beam/colab/run_plan.py`, the same code the local
dry run used (`python beam/colab/run_plan.py --out-dir /tmp/dry --duration 2
--seeds-per-split 1`). See `docs/phase1-data.md` §4 for the blocker sweep.

## Output

`runs/<split>/run_<seed>.h5` (one file per run) and one merged `.h5` per split, one HDF5 group per seed — splits are **by whole run / disjoint
seed**, never by random time steps (consecutive 10 ms samples are near-duplicates):

| file | scene | seeds |
|---|---|---|
| `train.h5` | `simple_street_canyon` | 0–9 |
| `val.h5` | `simple_street_canyon` | 100–102 |
| `test_seen.h5` | `simple_street_canyon` | 200–202 |
| `test_cars.h5` | `simple_street_canyon_with_cars` (intermediate) | 300–302 |
| `test_etoile.h5` | `etoile` (hard; seen during phase-1.4 development) | 400–402 |
| `val_shift.h5` | `munich` (model selection under scene shift only) | 500–505 |
| `test_etoile_final.h5` | `etoile` (clean final test, evaluated once) | 410–412 |
| `train_gen.h5` | procedural `gen_1000`–`gen_1019`, 2 runs each (multi-scene training) | 600–639 |
| `val_gen.h5` | procedural `gen_2000`–`gen_2004`, 2 runs each (model selection) | 700–709 |

Generation is resumable: re-running skips any run whose `runs/<split>/run_<seed>.h5`
exists (written atomically), so a disconnect — or a planned split over several
sessions — just means running cells 1–5 and 7 again in a new session. Download the `.h5` files from Drive for the
training venv (`~/venvs/ns3ml`); the model inputs and labels are derived from them by
`beam/data/dataset.py`, so sweep period / blockage threshold / horizon can change without
regenerating.

## Out of Colab GPU quota? Finish on Kaggle

`beam/kaggle/generate_remaining.ipynb` runs the same plan headless on a Kaggle GPU and
writes the same `runs/<split>/run_<seed>.h5` files. `beam/kaggle/README.md` has the steps
and the command that merges runs downloaded from Drive and from Kaggle into the split
files.
