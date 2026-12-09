# Phase 1 — Beam / link / blockage prediction dataset (design)

This design doc defines the ray-traced dataset we generate with Sionna RT to train
the phase-1 predictors: **best beam, link quality (SNR) and upcoming blockages a few
hundred milliseconds ahead**. It is written to be read before any large data run.

The data lives in files and is consumed by the ns-3 / PyTorch side separately (two
venvs: `~/venvs/sionna` for ray tracing, `~/venvs/ns3ml` for the rest).

---

## 1. Scene

**We reuse the built-in `simple_street_canyon` scene** (Sionna RT asset), not a
hand-built one. Why:
- Its geometry already matches `docs/scenario.md`: a street canyon ~186 m long (x axis)
  with buildings on both sides up to ~50 m — our scenario asks for a ~200 m street with
  buildings both sides.
- It is validated and loads in <1 s, so we spend the compute budget on the sweep over
  UEs / blockers / time, not on modelling geometry.
- Building a bespoke scene (OpenStreetMap → Blender → Mitsuba) is possible but is phase-2
  work (real geometry, Sionna RT traces from OSM); for phase-1 prediction a canonical
  canyon is enough to learn beam/blockage dynamics.

**gNB placement:** on the side of the street, 10 m high, mid-canyon — `[0, -8, 10]`
(x=mid, y toward one kerb, z=10), matching the scenario's side-mounted gNB.

**Held-out UNSEEN scene (generalization test):** a *geometrically different* canyon —
`simple_street_canyon_with_cars` (different building layout + parked cars) and, if time
allows, `etoile` (a very different urban junction). The model is trained only on
`simple_street_canyon`; the unseen scene tests whether the predictor generalizes to a
street it has never seen, which is the real question for deployment.

---

## 2. Antennas and DFT beam codebook

- **gNB:** 8×8 uniform planar array (UPA), λ/2 spacing, at 28 GHz. 64 elements.
- **UE:** 1×2 array (2 elements), λ/2 spacing.
- Both as Sionna `PlanarArray` with `synthetic_array=True`, so the ray tracer returns a
  per-antenna-element channel and we apply beamforming in post-processing.

**Codebook: a 2-D DFT codebook of `N_beam = 64` beams (8 azimuth × 8 elevation).**
Each beam `b = (m,n)` has the weight vector
`w_{m,n} = a_az(m) ⊗ a_el(n)`, where `a` are DFT steering vectors
`a(k)[i] = exp(j·2π·k·i / N) / √N`, `k ∈ {0..7}`. This is the standard Type-I-like DFT
grid-of-beams: 64 beams exactly tile the 8×8 array's angular resolution with no
oversampling. Justification for 64 (vs 32 or 256):
- 64 = one beam per array "DFT bin", the natural resolution of an 8×8 UPA. Fewer beams
  (e.g. coarse 4×4=16) would under-resolve the ~13° beamwidth; more (oversampled
  16×16=256) gives finer pointing but 4× the label space and compute for little gain at
  this array size.
- A 64-way classification (best-beam index) is a tractable, meaningful learning target.
- `--n-az` / `--n-el` are configurable, so we can switch to 256 later for an ablation.

**Beam-gain vector (the core feature), per UE per time step:**
From the ray tracer we form the narrowband channel `H` (shape `2 × 64`: UE-ant × gNB-ant)
by summing the complex path amplitudes. For each beam `b` the received beam gain is

```
g_b = || H · w_b ||²            (sum over the 2 UE antennas = MRC combining)
```

giving a length-64 vector `g = [g_0 … g_63]` in dB. This is exactly "the received
power on every beam of the codebook" the task asks for. Absolute **SNR per beam**:

```
SNR_b (dB) = P_tx(dBm) + 10·log10(g_b) − N0(dBm),
N0 = kTB·NF :  B = 100 MHz, NF = 7 dB  →  N0 ≈ −174 + 10log10(100e6) + 7 ≈ −87 dBm
```

with `P_tx = 40 dBm` (scenario). The **serving beam** at time `t` is `argmax_b SNR_b`.

---

## 3. Mobility (UEs)

Matching `docs/scenario.md`:
- **Robots (URLLC):** 1–2 m/s, on the sidewalks (`y = ±4 m` from the street centre).
- **Pedestrians (eMBB):** ~1.4 m/s, sidewalks.
- (Static mMTC sensors are not needed for *beam* prediction; omitted here.)

Each UE gets a trajectory: a start position on a sidewalk (x random in `[5, 180]`,
y = ±4, z = 1.5 m), a near-constant along-street velocity (speed sampled per class,
direction ±x), and **specular reflection at the street ends** so it stays in-scene.
Small per-step lateral jitter (σ = 0.1 m) adds realism without leaving the sidewalk.
Positions are advanced by `Δt` each step: `p ← p + v·Δt`.

---

## 4. Blockers (buses / trucks)

- Modelled as **cuboids** (a city bus ≈ 12 m × 2.5 m × 3.4 m) added to the scene with
  `scene.edit(add=…)` and a metal-like radio material, placed in the **driving lane**
  (`y ≈ 0`, between the gNB and the sidewalks).
- They move **along the street at ~10 m/s**. Between time steps we simply reassign the
  object's transform: `bus.position = [x0 + v·t, y, z]` (and set `bus.velocity` so the
  ray tracer can also produce Doppler). Sionna RT re-evaluates occlusion every call, so
  when a bus sits between the gNB and a UE the **LOS path disappears** and the channel
  drops to reflected/diffracted paths — a real blockage event.
- 1–2 buses, looping along the canyon with random start phases, give intermittent
  blockages of realistic duration (a 12 m bus crossing a ~3 m LOS corridor at 10 m/s
  blocks for ≈ (12+3)/10 ≈ 1.5 s per pass).

Moving objects by reassigning `position` (rather than reloading the scene) is the cheap
path: the acceleration structure is updated in place.

---

## 5. Sampling

- **Time step Δt = 10 ms.** Why: (a) the prediction horizons are 100/200/300 ms, i.e.
  10/20/30 steps — we need several steps per horizon; (b) a bus blockage lasts ~1.5 s, so
  10 ms resolves its onset and recovery (~150 steps across an event); (c) 10 ms is fine
  enough that the best beam changes by at most ~1 DFT bin between steps (UE moves ≤2 cm),
  so trajectories are smooth and learnable. `--dt-ms` is configurable; 20 ms is a
  fallback if compute is tight (halves cost, still ≥5 steps per horizon).
- **One ray-trace call per time step** covers *all* UEs at once (each UE is a Receiver),
  so cost scales with time steps and scene complexity, not strongly with UE count.

**Split plan (sizes are targets for the full run, confirmed against the pilot in §8):**

| Split | Scene (geometry) | Runs × UEs × duration | Purpose |
|---|---|---|---|
| train | simple_street_canyon | 10 × 4 × 60 s | fit the predictor |
| val | simple_street_canyon | 3 × 4 × 60 s | tune / early-stop |
| test (seen) | simple_street_canyon | 3 × 4 × 60 s | in-distribution test |
| test (unseen) | canyon_with_cars / etoile | 3 × 4 × 60 s | **generalization** |

Each *run* has its own seed → distinct UE trajectories and bus phases. ~19 runs ×
6000 steps = ~114k ray-trace calls for the full dataset.

---

## 6. Labels to derive

Stored per time step, labels for a horizon `h ∈ {100, 200, 300} ms` (= 10/20/30 steps)
are derived by shifting:

- **`best_beam[t+h]`** — the serving beam index at `t+h` (64-way classification target).
- **`future_snr[t+h]`** — the SNR (dB) of that future best beam (regression target).
- **`blockage[t+h]`** — a binary flag. Primary definition = **geometric**: the direct
  (LOS) path between gNB and UE is occluded at `t+h` (the ray tracer tells us whether a
  depth-0 LOS path exists — exact ground truth). Secondary / cross-check =
  **SNR-based**: best-beam SNR at `t+h` drops **> X = 10 dB** below its running baseline
  (median over the preceding 200 ms).
  - Why X = 10 dB: at 28 GHz a LOS→NLOS transition typically costs 15–30 dB, so 10 dB
    captures genuine blockages while staying above small-scale fading (a few dB). We store
    the raw SNR too, so X can be retuned without regenerating data.

We store the raw per-step quantities (`best_beam`, `snr_db`, `los_blocked`) and derive the
horizon-shifted labels in the dataloader, so horizons/thresholds can change without a new
ray-trace run.

---

## 7. Dataset format, layout, seeds

**Format: HDF5** (`h5py`) — one file per split, one group per run, so partial reads and
appends are cheap.

```
<split>.h5
├─ attrs: freq_hz, n_az, n_el, n_beam, dt_ms, scene, tx_pos, p_tx_dbm, n0_dbm,
│         sionna_rt_version, git_commit, created_utc
└─ run_000/ … run_NNN/
     ├─ attrs: seed, n_ue, n_bus, duration_s, ue_class[]
     ├─ time_s        [T]            float32
     ├─ positions     [T, N_UE, 3]   float32   # UE xyz
     ├─ bus_pos       [T, N_BUS, 3]  float32
     ├─ beam_gain_db  [T, N_UE, 64]  float32   # the beam-gain vector (feature)
     ├─ snr_db        [T, N_UE]      float32   # serving-beam SNR
     ├─ best_beam     [T, N_UE]      int16     # serving-beam index 0..63
     └─ los_blocked   [T, N_UE]      uint8     # 1 = LOS occluded
```

**Size estimate:** the feature `beam_gain_db` dominates: `T·N_UE·64·4 B`. Full dataset
≈ 19 runs × 6000 steps × 4 UE × 64 × 4 B ≈ **120 MB** for the beam gains (+ ~10 % for the
rest) → **~130 MB total**. Tiny; the cost is compute, not storage. Raw data is gitignored
(`beam/data/datasets/`, `*.h5`); only code, this doc, configs and small figures are
committed.

**Seed policy:** each run is driven by a single integer seed via
`np.random.default_rng(seed)`, which fixes UE start positions, speeds, directions and bus
start phases. Sionna's `PathSolver(seed=…)` is also fixed. Seeds are recorded per run in
the HDF5 attrs, so any run is exactly reproducible. Split seed ranges are disjoint
(train 0–9, val 100–102, test-seen 200–202, test-unseen 300–302).

---

## 8. Compute: pilot, extrapolation, local vs cloud

The pilot (§ step 1.2.5) is **1 run, 4 UEs, 10 s, 1–2 buses** = 1000 steps. From the
smoke test (~1.9 s per solver call, 1 RX, max_depth 5) a 4-UE call with a bus is expected
at ~2–4 s/step, i.e. a **~30–60 min pilot on this CPU** — this is measured for real and
reported with the pilot results, and anything over ~20 min is confirmed with the user
before launching.

Extrapolating to the full ~114k calls → **tens of CPU-hours**, which is impractical on
this laptop (no NVIDIA GPU; Intel Iris Xe is not supported by Dr.Jit CUDA). Plan:
- **Local (this CPU):** the pilot, all code/debugging, the sanity-check figures, and the
  design of the generator. Keep `max_depth` modest (3–5) and reuse one solver.
- **Cloud (Colab / Kaggle, NVIDIA GPU):** the full dataset generation. Sionna RT on a GPU
  (CUDA Dr.Jit backend) is ~10–100× faster, turning tens of CPU-hours into ~1–2 GPU-hours.
  The same `beam/data/generate_dataset.py` runs there unchanged (variant auto-selects CUDA
  when a GPU is present); we sync the resulting `.h5` files back.

The final local-vs-cloud recommendation and the measured numbers are in the step-1.2
report.
