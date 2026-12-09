# Colab: full dataset generation (GPU)

The phase-1 dataset (~114k ray-trace calls) is ~11 CPU-hours on the laptop but ~1–2 h on
a free Colab GPU. This folder holds the notebook that does it; the laptop is only for the
pilot, debugging and sanity figures (see `docs/phase1-data.md` §8).

## Run it

1. Open `generate_full_dataset.ipynb` in Google Colab
   (File → Upload notebook, or open it from the GitHub repo).
2. **Runtime → Change runtime type → GPU** (a free T4 is enough).
3. Run the cells top to bottom. They:
   - check the GPU,
   - clone this repo (public — no token),
   - install `sionna-rt` from `beam/requirements-sionna.txt` (same pins as the laptop),
   - mount Google Drive and write the `.h5` files to
     `MyDrive/beamslice/datasets/`,
   - generate every run in the plan, and print a blockage sanity check.

The same `beam/data/generate_dataset.py` runs unchanged — on a GPU runtime Dr.Jit picks
the CUDA backend automatically.

## Before a real full run — set two things in cell 5

- `N_BUS`, `N_TRUCK`: the blocker density the **blocker sweep** picks for ~5–10 %
  SNR-drop events (the sweep is still pending; the notebook ships with a placeholder
  `4 bus + 2 truck`).
- `DURATION`: 60 s per run for the full dataset (the pilot used 10 s).

## Output

One `.h5` per split, one HDF5 group per seed — splits are **by whole run / disjoint
seed**, never by random time steps (consecutive 10 ms samples are near-duplicates):

| file | scene | seeds |
|---|---|---|
| `train.h5` | `simple_street_canyon` | 0–9 |
| `val.h5` | `simple_street_canyon` | 100–102 |
| `test_seen.h5` | `simple_street_canyon` | 200–202 |
| `test_cars.h5` | `simple_street_canyon_with_cars` (intermediate) | 300–302 |
| `test_etoile.h5` | `etoile` (hard) | 400–402 |

Generation is resumable: re-running skips any seed whose group already exists, so a
disconnect just means rerunning the cell. Download the `.h5` files from Drive for the
training venv (`~/venvs/ns3ml`); the model inputs and labels are derived from them by
`beam/data/dataset.py`, so sweep period / blockage threshold / horizon can change without
regenerating.
