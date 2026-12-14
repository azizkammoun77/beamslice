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

**Held-out UNSEEN scenes (generalization test) — two difficulty levels.** The model is
trained only on `simple_street_canyon`; these two scenes, never seen in training, test
whether the predictor generalizes to a street it was not fitted on — the real question
for deployment:
- **Intermediate — `simple_street_canyon_with_cars`:** same canyon geometry but with
  parked cars added. A mild distribution shift (extra low scatterers / partial
  occluders) that still shares the overall street layout.
- **Hard — `etoile`:** a very different, large urban junction (multiple radiating
  avenues, open intersection). A strong shift in geometry and multipath structure;
  the predictor's accuracy here is the pessimistic bound on generalization.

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

### 2.1 Model inputs vs ground truth (realistic measurement)

**A real gNB does not measure all 64 beams every 10 ms.** The full 64-beam SNR vector
is expensive to sweep, so in a real system it is refreshed only periodically (an
SSB/CSI-RS beam sweep), while the *serving* beam is monitored continuously. We mirror
that split so the model is never fed information a real gNB would not have:

- **Ground truth (stored, never a model input):** the full per-step 64-beam vector
  `beam_snr_db[t]`. We keep it at every step only to *derive labels and analysis*
  (true best beam, true SNR, blockage), never as a live feature.
- **Model inputs (a view/transform, not stored):** produced from the stored data by
  `beam/data/dataset.py::ssb_sweep_view`:
  - `serving_snr_db[t]` — SNR on the UE's **currently held** beam at *every* step
    (continuous monitoring → drops during a blockage even if the sweep is stale).
  - `held_sweep_vec[t]`, `held_best_beam[t]` — the full 64-beam vector and chosen beam
    from the **most recent periodic sweep**, *held* between sweeps.
  - `time_since_sweep_ms[t]`.
  - **Sweep period = 20 ms by default (`--sweep-ms`), configurable.** Because it is a
    transform over the stored data, the period can change **without regenerating the
    ray-traced dataset** — we can study how input staleness hurts prediction for free.

This keeps the realism knob (how often the gNB really sweeps) orthogonal to the
expensive ray tracing.

---

## 3. Mobility (UEs)

Matching `docs/scenario.md`:
- **Robots (URLLC):** 1–2 m/s, on the sidewalks (`y = ±4 m` from the street centre).
- **Pedestrians (eMBB):** ~1.4 m/s, sidewalks.
- (Static mMTC sensors are not needed for *beam* prediction; omitted here.)

Each UE gets a trajectory: a start position on a sidewalk (x random in `[-85, 85]`,
i.e. inside the canyon, whose x extent is ≈ [−94, 92] with the gNB at x = 0;
y = ±4 with UEs split across both sidewalks, z = 1.5 m), a near-constant along-street
velocity (speed sampled per class, direction ±x), and **specular reflection at the street ends** so it stays in-scene.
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
- **Trucks (≈ 10 m × 2.6 m × 4.0 m)** are taller blockers that occlude a higher LOS
  corridor (far UEs whose ray clears a 3.4 m bus can still be blocked by a 4 m truck).
  The generator takes a list of blocker *specs* (`make_blockers`); `--n-bus` and
  `--n-truck` set how many of each, all placed on the ground (`z = height/2`) in the
  driving lane. A blocker **sweep** picks the density for the full run, aiming at
  ~5–10 % SNR-drop steps. Measured locally (10 s, seed 0, 4 UEs, +2 trucks, §6 label):

  | n_bus | SNR-drop steps | events / mean dur. | beam changes | LOS-lost steps |
  |---|---|---|---|---|
  | 4 | 2.1 % | 2 / 425 ms | 1.0 /s per UE | 11.3 % |
  | 6 | 2.7 % | 3 / 357 ms | 1.3 /s per UE | 11.5 % |

  **Chosen: n_bus = 6 + 2 trucks**, the closer of the two, though still below target.
  The gNB is at y = −8, so only blockers in the y = +2 lane can occlude, and only for
  UEs on the y = +4 sidewalk. In this seed one UE carries every event (8.5 % / 10.7 % of
  its steps). LOS loss is about 4× more frequent than SNR drop (`los_only` ≈ 9 % of
  UE-steps), because canyon reflections often keep the SNR within 10 dB.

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

**The split is by whole simulation run (disjoint seeds), never by random time steps.**
Consecutive 10 ms samples within a run are almost identical (a UE moves ≤2 cm, the best
beam changes by at most ~1 DFT bin), so a random per-step split would leak nearly
duplicate neighbours from the same trajectory into train *and* test — inflating the
apparent accuracy and hiding exactly the generalization we care about. Train / val /
test therefore never share a run or a seed; the dataloader draws windows only from
within a single run, and whole runs are assigned to one split.

---

## 6. Labels to derive

Stored per time step, labels for a horizon `h ∈ {100, 200, 300} ms` (= 10/20/30 steps)
are derived by shifting:

- **`best_beam[t+h]`** — the serving beam index at `t+h` (64-way classification target).
- **`future_snr[t+h]`** — the SNR (dB) of that future best beam (regression target).
- **`blockage[t+h]`** — a binary flag, with a **primary** and a **secondary** definition:

  **PRIMARY = SNR-drop** (`dataset.py::snr_drop_blockage`). This is the label that
  matters, because *loss of SNR is what actually drops packets* — a link can lose its
  geometric LOS yet keep serviceable SNR via a strong reflection, and that is not an
  outage worth predicting. Precise definition:

  ```
  R(t)        = median of best-beam SNR over the UNBLOCKED samples (blockage = 0)
                of the strictly-causal window [t − W, t)
                (the W = 200 ms of samples immediately BEFORE t, not including t);
                if that window holds < 5 unblocked samples, R(t) = R(t − 1) (held)
  blockage(t) = 1   iff   best_snr(t) < R(t) − X,   X = 10 dB
  ```

  - **The pre-drop reference is held for the whole drop.** Blocked samples are
    excluded from the median, so once a drop starts R stays at its pre-drop value and
    the label stays 1 until the SNR recovers to within X of it. A plain trailing median
    over all samples does not do this: after ~W/2 = 100 ms of a drop, the median has
    itself fallen to the dropped level and the label switches off. On the pilot
    geometry, a 1.49 s LOS loss (55 dB drop) was labelled for only 110 ms that way;
    with the held reference it is labelled for 1.40 s.

  - The reference is the **best achievable SNR** (max over the codebook = `snr_db`),
    not the stale serving beam, so the label flags degradation of the *link itself*,
    not a sweep that merely pointed at the wrong beam.
  - `W = 200 ms` trailing median is robust to a single-step fade spike and to the slow
    drift of SNR as the UE walks; it is strictly causal so it never peeks at the drop.
  - The first `< 5` samples of a run have no baseline and are labelled 0.
  - Caveat: a *permanent* drop of more than X (e.g. a UE walking into a deep-NLOS
    area) keeps the label on until the SNR comes back; we check the longest events in
    the sweep for such latching.
  - Why X = 10 dB: a 28 GHz LOS→NLOS transition costs 15–30 dB, so 10 dB captures
    genuine blockages while staying above small-scale fading (a few dB).

  **SECONDARY = geometric LOS** (`los_flags` → `los_blocked`): the direct zero-interaction
  path between gNB and UE is absent at `t+h` (exact ray-tracer ground truth). Kept as a
  cross-check and a physical explanation of a drop.

  **We report how often the two disagree** (`dataset.py::label_disagreement`), over all
  UE-steps of the sweep: `los_only` (LOS lost but SNR held — a strong reflection saved
  the link, *not* an outage) and `snr_only` (SNR dropped ≥10 dB with LOS still present —
  fading or a bad held beam). A large `los_only` fraction is the concrete evidence that
  the geometric flag over-counts outages and that the SNR-drop label is the right primary.

Both X and W are arguments of the view, and horizon-shifted labels are derived in the
dataloader from the stored raw quantities (`best_beam`, `snr_db`, `los_blocked`,
`beam_snr_db`), so horizons/thresholds/sweep-period change **without a new ray-trace run**.

---

## 7. Dataset format, layout, seeds

**Format: HDF5** (`h5py`) — one file per split, one group per run, so partial reads and
appends are cheap.

```
<split>.h5
├─ attrs: freq_hz, n_az, n_el, n_beam, dt_ms, scene, tx_pos, p_tx_dbm, n0_dbm,
│         sionna_rt_version, git_commit, created_utc
└─ run_000/ … run_NNN/
     ├─ attrs: seed, n_ue, n_bus, n_truck, n_blocker, duration_s, ue_class[], blocker_kind[]
     ├─ time_s        [T]            float32
     ├─ positions     [T, N_UE, 3]   float32   # UE xyz
     ├─ bus_pos       [T, N_BUS, 3]  float32
     ├─ beam_snr_db   [T, N_UE, 64]  float32   # per-beam SNR = the beam-gain vector (feature)
     ├─ snr_db        [T, N_UE]      float32   # serving-beam SNR
     ├─ best_beam     [T, N_UE]      int16     # serving-beam index 0..63
     └─ los_blocked   [T, N_UE]      uint8     # 1 = LOS occluded
```

**Size estimate:** the feature `beam_snr_db` dominates: `T·N_UE·64·4 B`. Full dataset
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

The pilot (§ step 1.2.5) is **1 run, 4 UEs, 10 s, 2 buses** = 1000 steps. **Measured**
on this CPU: **~0.33–0.40 s per solver call** (4 UEs + 2 buses, max_depth 3) — the smoke
test's 1.9 s was almost all one-time Dr.Jit JIT warmup. So the pilot is **~6–7 min**, well
under the 20-min threshold.

Extrapolating to the full ~114k calls → **~11 CPU-hours** at max_depth 3 (~16 h at depth
5), which is impractical on this laptop (no NVIDIA GPU; Intel Iris Xe is not supported by
Dr.Jit CUDA). Plan:
- **Local (this CPU):** the pilot, all code/debugging, the sanity-check figures, and the
  design of the generator. Keep `max_depth` modest (3–5) and reuse one solver.
- **Cloud (Colab / Kaggle, NVIDIA GPU):** the full dataset generation. Sionna RT on a GPU
  (CUDA Dr.Jit backend) is ~10–100× faster, turning tens of CPU-hours into ~1–2 GPU-hours.
  The same `beam/data/generate_dataset.py` runs there unchanged (variant auto-selects CUDA
  when a GPU is present); we sync the resulting `.h5` files back.

The final local-vs-cloud recommendation and the measured numbers are in the step-1.2
report.
