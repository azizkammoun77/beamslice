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

**Planned for phase 1.4 (dataloader, no code yet):** the model inputs (`serving_snr_db`
and the held SSB sweep vector) will be made measurement-realistic in the dataloader:
- a **measurement floor**: beams below a detectability threshold are set to the floor
  value (a real UE cannot report a beam it does not detect);
- **1 dB quantization**, like 3GPP RSRP reporting (1 dB steps).

Both are transforms of the inputs only; the raw HDF5 (`beam_snr_db`, `snr_db`, …) stays
unchanged and the labels are still derived from the unquantized ground truth.

---

## 3. Mobility (UEs)

Matching `docs/scenario.md`:
- **Robots (URLLC):** 1–2 m/s, on the sidewalks (`y = ±4 m` from the street centre).
- **Pedestrians (eMBB):** ~1.4 m/s, sidewalks.
- (Static mMTC sensors are not needed for *beam* prediction; omitted here.)

Each UE gets a trajectory: a start position on a sidewalk (x random in `[-85, 85]`,
i.e. inside the canyon, whose x extent is ≈ [−94, 92] with the gNB at x = 0;
y = ±4, z = 1.5 m), a constant along-street speed (sampled per class, direction ±x), and
**specular reflection at the street ends** so it stays in-scene. There is no lateral
motion: each UE keeps its sidewalk y. Positions are advanced by `Δt` each step:
`p ← p + v·Δt`. `n_ue_plus` sets how many UEs walk on the +y sidewalk (the far side from
the gNB, the only side a passing bus can block, see §4); unset, UEs alternate in pairs.

**Per-scene placement** (`scene_overrides` in `pilot.yaml`, checked by
`beam/tests/preflight_positions.py`: every UE, blocker and the gNB on free ground and
inside the scene for the full run, and a blocker lane between every +y UE and the gNB):
- `simple_street_canyon_with_cars`: parked cars occupy y ∈ [−5.75, −4.0] at x ≈ −30, 2,
  30, so the −y sidewalk moves to **y = −7** (`sidewalk_y_neg`).
- `etoile`: the strip y ∈ [−12, 8] is free ground only for x ∈ [−200, 40], so the street
  frame shifts there: gNB at **x = −60**, UEs in x ∈ [−145, 25], blockers in [−150, 30].
- `munich` (shift-validation scene, added after phase-1.4 stage 1): its streets are not
  aligned with the scene axes, so the config has a **street frame**
  (`street_frame: {origin, heading_deg}`). All placement keys stay in the local frame
  (x along the street, y across), and `generate_dataset.to_scene` rotates and shifts them
  into the scene; the gNB array, the UE arrays and the blocker boxes get the same yaw, so
  the gNB boresight runs along the street as in the canyon. The chosen street is a
  straight ~21 m wide canyon (buildings on both sides, cross streets every 50–80 m),
  origin (−255, −14), heading 158°, found by scanning the top-down free-ground map for
  straight two-sided streets ≥ 13 m wide. With the default local placement (gNB at
  (0, −8, 10), UEs and buses in x ∈ [−85, 85]) everything stays on free ground. Unset,
  the frame is the identity, and canyon/cars/etoile runs are unchanged (a regenerated
  canyon run matches the stored one: identical positions, beams and LOS flags).
  The positions pre-flight checks in the local frame, mapping every probe into the
  scene; a 10° heading error already fails it.
  florence (one-sided street on a piazza, like etoile) and san_francisco (no flat
  ground) were rejected.
  Munich is the opposite shift from etoile: in a 10 s local run (seed 500) buses cut LOS
  on 25 % of UE-steps, but the dense facades keep a reflected path within 10 dB, so only
  1.1 % are SNR-drop (SNR levels and beam spread match the canyon: median best SNR 53 dB,
  17 distinct best beams). With so few drops, val_shift has **6 seeds** (500–505) so that
  model selection under shift sees enough drop events.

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

  The gNB is at y = −8, so only blockers in the y = +2 lane can occlude, and only for
  UEs on the y = +4 sidewalk; in that seed one UE carried every event. So, without adding
  blockers, the UE mix moved to the blockable side: **8 UEs, 6 on y = +4, 2 on y = −4**
  (`n_ue_plus = 6`), n_bus = 6 + 2 trucks:

  | seed (10 s) | SNR-drop steps | events / mean dur. | beam changes | LOS-lost steps | ms/step |
  |---|---|---|---|---|---|
  | 0 | 7.9 % | 5 / 1260 ms (max 2730) | 0.78 /s per UE | 39.9 % | 596 |
  | 1 | 0.04 % | 1 / 30 ms | 0.65 /s per UE | 0.0 % | 562 |

  Seed 1 is real, not a bug: all +y UEs stay at x < −11 and all +lane blockers start at
  x > −3 moving +x, so none crosses a LOS path within 10 s. A 10 s seed is too short to
  estimate the rate (a 60 s run has each blocker cross the street ~3.5×). A geometric
  LOS proxy (a +lane blocker covering the point where the gNB→UE ray crosses the lane),
  calibrated on the ray-traced runs above (SNR-drop ≈ 0.31 × proxy), gives for the
  **60 s runs of the plan: ~5.5 % SNR-drop (train, per-seed 4.1–6.0 %), ~6 % (val /
  test-seen / test-cars), ~5.7 % (etoile)**: in the 5–10 % target.
  10 s pre-flight runs in each scene (seeds 900–902, outside the plan): canyon 4.6 %,
  cars 5.5 %, etoile 16.0 % SNR-drop.

  **Chosen: n_bus = 6 + 2 trucks, 8 UEs with n_ue_plus = 6** (`beam/colab/run_plan.py`).
  ~5× more UE-steps lose LOS than drop SNR in the canyon: reflections often keep the
  SNR within 10 dB. In the open etoile plaza almost every LOS loss is an SNR drop.
  8 UEs cost ~1.35× the 4-UE time per step (≈ 560–600 vs 420 ms).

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

**Split plan (`beam/colab/run_plan.py::PLAN`):**

| Split | Scene (geometry) | Runs × UEs × duration | Purpose |
|---|---|---|---|
| train | simple_street_canyon | 10 × 8 × 60 s | fit the predictor |
| val | simple_street_canyon | 3 × 8 × 60 s | tune / early-stop |
| test (seen) | simple_street_canyon | 3 × 8 × 60 s | in-distribution test |
| test (unseen) | canyon_with_cars, etoile | 3 + 3 × 8 × 60 s | **generalization** |
| val_shift | munich | 6 × 8 × 60 s | model selection under scene shift only (added after stage 1) |
| test_etoile_final | etoile | 3 × 8 × 60 s | clean final test, evaluated once (added after stage 1) |
| train_gen | 20 procedural canyons (`gen_1000`–`gen_1019`) | 40 × 8 × 60 s | multi-scene training, with train (§10) |
| val_gen | 5 other procedural canyons (`gen_2000`–`gen_2004`) | 10 × 8 × 60 s | model selection on unseen generated scenes (§10) |

Each *run* has its own seed → distinct UE trajectories and bus phases. The first 22 runs
× 6000 steps = 132k ray-trace calls; the two added splits are 9 more runs (54k calls; val_shift has 6 seeds because munich has few SNR drops, §3).
**test_etoile (seeds 400–402) was seen during development**: the stage-2 input design
(scene-independent inputs) was decided after looking at its stage-1 results, so it is no
longer a clean test. It is kept and reported, labelled as such; the clean final etoile
test is `test_etoile_final` (fresh seeds 410–412).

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
  - The hold is bounded: after **3 s** of continuous label (`max_hold_ms`, ~2× the
    longest bus/truck blockage) R re-baselines to the median of all samples in the
    window, i.e. the new level. A *permanent* drop of more than X (a UE walking into
    deep NLOS) is therefore flagged for 3 s, not for the rest of the run.
  - Unit tests (`beam/tests/test_dataset.py`): 1.5 s step drop → labelled exactly
    1.5 s; 50 ms dip → 50 ms; drop before a baseline exists → 0, drop right after → full;
    permanent drop → 3 s; 2 dB fading noise → never; labels and the SSB input view at t
    do not change when the future (> t) is scrambled; `horizon_label[t] = x[t+h]`.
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
│         sionna_rt_version, git_commit, created_utc, max_depth, gen_seconds,
│         ms_per_step_steady, mitsuba_variant,
│         street_origin, street_heading_deg   # runs generated after stage 1
│         (tx_pos, positions and bus_pos are in scene coordinates)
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

**Size (measured, gzip):** 1.82 MB per 1000 steps with 8 UEs → ~10.9 MB per 60 s run (measured: 10.5 MB, §9) →
~240 MB for the 22 runs, ~480 MB on Drive (per-run files + merged split files). Tiny;
the cost is compute, not storage. Raw data is gitignored
(`beam/data/datasets/`, `*.h5`); only code, this doc, configs and small figures are
committed.

**Seed policy:** each run is driven by a single integer seed via
`np.random.default_rng(seed)`, which fixes UE start positions, speeds, directions and bus
start phases. Sionna's `PathSolver(seed=…)` is also fixed. Seeds are recorded per run in
the HDF5 attrs, so any run is exactly reproducible. Split seed ranges are disjoint
(train 0–9, val 100–102, test-seen 200–202, test-cars 300–302, test-etoile 400–402,
val-shift 500–505, test-etoile-final 410–412, train-gen 600–639, val-gen 700–709);
procedural scene seeds are disjoint too (train-gen 1000–1019, val-gen 2000–2004).
`beam/colab/run_plan.py::check_disjoint` asserts both before any run is generated.

---

## 8. Compute: pilot, extrapolation, local vs cloud

The pilot (§ step 1.2.5) is **1 run, 4 UEs, 10 s, 2 buses** = 1000 steps. **Measured**
on this CPU: **~0.33–0.40 s per solver call** (4 UEs + 2 buses, max_depth 3) — the smoke
test's 1.9 s was almost all one-time Dr.Jit JIT warmup. So the pilot is **~6–7 min**, well
under the 20-min threshold.

**Full plan, measured in the local dry run** (`run_plan.py`, 2 s, 1 seed per split,
8 UEs + 8 blockers): 518–590 ms/step canyon, 616 cars, 804 etoile → 132k steps ≈
**22 CPU-hours** at max_depth 3, which is impractical on this laptop (no NVIDIA GPU; Intel Iris Xe is not supported by
Dr.Jit CUDA). Plan:
- **Local (this CPU):** the pilot, all code/debugging, the sanity-check figures, and the
  design of the generator. Keep `max_depth` modest (3–5) and reuse one solver.
- **Cloud (Colab / Kaggle, NVIDIA GPU):** the full dataset generation. Sionna RT on a GPU
  (CUDA Dr.Jit backend) is expected to be ~10–100× faster (measured: ~4×, see §9) →
  ~0.2–2.2 GPU-hours plus ~22 × (scene load + JIT warm-up). The same
  `beam/data/generate_dataset.py` runs there unchanged (`--variant auto`:
  `cuda_ad_mono_polarized` when a GPU initialises, else `llvm_ad_mono_polarized`; printed
  and stored as the `mitsuba_variant` attr; the notebook's benchmark cell fails if a GPU is
  visible but CUDA was not used and projects the plan's hours), driven by `beam/colab/run_plan.py`: each run is saved to Drive as soon
  as it is done and existing runs are skipped (resume tested locally by killing a run
  mid-way: the 2 saved runs were skipped, the interrupted one was regenerated, nothing
  duplicated). Train was generated on Colab; the other splits run headless on Kaggle
  (`beam/kaggle/generate_remaining.ipynb`, same `run_plan.py` code path, time-budgeted
  so a version never hits Kaggle's 12 h kill). `run_plan.py --merge-from` builds the
  split files from runs downloaded from both, checking each run's seed and scene.
- **Determinism:** the same seed gives identical positions, best beams, LOS flags and
  SNR-drop labels, but the multithreaded Dr.Jit backend sums floats in a varying order
  (bit-identical with one thread, ~3.5× slower; GPU atomics are expected to behave the
  same way). In the canyon and cars scenes that moves SNRs by < 0.002 dB. In etoile's
  complex geometry a ray near an edge occasionally finds a weak path in one run and not
  the other: best-beam SNR differs by up to 0.12 dB and a few weak beams by several dB
  (99th percentile 0.0015 dB). The determinism check (`preflight_data.py --same`)
  therefore requires: discrete outputs and SNR-drop labels identical, the 99th
  percentile of per-beam SNR differences ≤ 0.01 dB, best-beam SNR differences ≤ 0.5 dB.
  All three scenes pass.

---

## 9. Final dataset (generated 2026-12-15, shift splits 2026-12-16)

The first 22 runs generated on GPU (`cuda_ad_mono_polarized`, 129–147 ms/step steady, first
run of each split — ~4× the local CPU, not 10–100×). Train on Colab; val and the three
test splits on Kaggle (notebook `generate_remaining`, version 1). Merged locally with
`run_plan.py --merge-from` into `data/raw/beam/full/<split>.h5` (gitignored); all five
files PASS `preflight_data.py`. val run_100/101 existed on both Drive and Kaggle; the
Kaggle copies were used. The 9 shift-split runs (val_shift, test_etoile_final) were
generated afterwards on Kaggle (`generate_remaining`, version 2), merged the same way;
both files PASS `preflight_data.py`.

Each run: 60 s, dt 10 ms (6000 steps), 8 UEs (6 on y=+4, 2 on y=−4), 6 buses + 2 trucks.

| split | scene | seeds | runs | UE-samples | SNR-drop | LOS-lost | drop events | mean / max event | P(LOS-lost \| drop) | P(drop \| LOS-lost) | beam changes | file |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train | canyon | 0–9 | 10 | 480 000 | **9.1 %** | 26.1 % | 433 | 1010 / 3020 ms | 87 % | 30 % | 0.98 /s/UE | 105.4 MB |
| val | canyon | 100–102 | 3 | 144 000 | **8.8 %** | 30.5 % | 146 | 872 / 2440 ms | 85 % | 25 % | 1.11 /s/UE | 31.6 MB |
| test_seen | canyon | 200–202 | 3 | 144 000 | **8.2 %** | 30.3 % | 121 | 981 / 3000 ms | 85 % | 23 % | 1.02 /s/UE | 31.7 MB |
| test_cars | canyon + cars | 300–302 | 3 | 144 000 | **6.7 %** | 28.7 % | 90 | 1067 / 3000 ms | 96 % | 22 % | 0.78 /s/UE | 31.8 MB |
| test_etoile | etoile | 400–402 | 3 | 144 000 | **26.8 %** | 28.0 % | 310 | 1247 / 3000 ms | 90 % | 87 % | 1.23 /s/UE | 32.0 MB |
| val_shift | munich | 500–505 | 6 | 288 000 | **2.5 %** | 23.1 % | 148 | 495 / 3000 ms | 98 % | 11 % | 1.17 /s/UE | 67.0 MB |
| test_etoile_final | etoile | 410–412 | 3 | 144 000 | **21.6 %** | 24.3 % | 246 | 1265 / 3100 ms | 91 % | 81 % | 0.90 /s/UE | 32.1 MB |

SNR-drop = §6 label (`snr_drop_blockage`, 200 ms window, 10 dB); LOS-lost = `los_blocked`;
an event is a maximal run of consecutive SNR-drop steps of one UE (bounded at ~3 s by
`max_hold_ms`). Total 1.49 M UE-samples, 331 MB merged. test_etoile (400–402) was seen
during development; test_etoile_final (410–412) is evaluated once, at the end.
Munich drops are rare and short (2.5 %, mean event 495 ms): reflections there keep 89 %
of LOS-lost samples above the threshold, so val_shift tests a lower-prevalence shift,
etoile a higher one.

**Backups of the raw runs** (the merged files can be rebuilt from either with
`run_plan.py --merge-from`):
- **Google Drive:** `MyDrive/beamslice/datasets/` — `runs/train/run_000…run_009.h5`
  (Colab) plus the downloaded zips.
- **Kaggle:** output of notebook `generate_remaining`, **version 1** —
  `datasets/runs/{val,test_seen,test_cars,test_etoile}/`; **version 2** —
  `datasets/runs/{val_shift,test_etoile_final}/`.

**Etoile is a shifted label distribution, not just a shifted scene.** Etoile has few
reflectors near the street, so once LOS is lost there is usually no reflected path within
10 dB: SNR-drop ≈ LOS-lost (93.6 % per-sample agreement, P(drop | LOS-lost) 87 %), giving
~27 % positives vs ~8 % in the canyon splits, where reflections keep 70–78 % of LOS-lost
samples above the drop threshold. For phase 1.4:
- report **prevalence-robust metrics** (PR-AUC with its prevalence baseline, balanced
  accuracy / per-class recall, F1 at a threshold fixed on val) rather than raw accuracy,
  and never compare etoile numbers to canyon numbers without the prevalence beside them;
- **check conformal coverage under shift**: calibrate on val (canyon), then measure the
  empirical coverage and set size separately on test_seen, test_cars and test_etoile;
  report the gap, and if etoile under-covers, say so rather than recalibrating on test.

## 10. Procedural multi-scene training data (domain randomization)

Stage 1 showed location memorization: models trained on one canyon fail on etoile
(docs/phase1-model.md §6.1). To train on many geometries without touching the held-out
scenes, `beam/data/scenes/procedural.py` builds **random straight urban canyons** as
Sionna RT scenes, each fully determined by a **scene seed** (`gen_<seed>`). The meshes
are written on demand to a cache (`$BEAMSLICE_SCENE_CACHE`, default
`/tmp/beamslice_scenes/v<GEN_VERSION>/`), so nothing binary is committed and Kaggle builds
the same scene from the seed. `generate_dataset.load_config` takes the placement (gNB,
lanes, sidewalks, blocker sizes) from the same seed, so the generator and the pre-flight
checks see identical geometry. Each run stores `scene`, `tx_pos` and `scene_params` (the
full JSON) in its own group attrs.

| parameter | distribution |
|---|---|
| street width (facade to facade) | U(12, 30) m |
| sidewalks | U(2.5, min(5, W/4)) m each; carriageway half-width c = W/2 − sidewalk |
| lanes | max(1, ⌊c / 3.25⌋) per direction; bus lane = kerb-side lane (p 0.7) else any; truck lane any; opposite direction mirrored at −y |
| cross streets | 10–20 m gaps on both sides, every 50–90 m (2–4 per scene) |
| buildings | 15–60 m long, alleys 0–4 m (p 0.5), setback 0–1.5 m (p 0.5), depth 12–30 m, height U(8, 40) m; 8–17 per scene |
| facade material | ITU concrete / glass / brick (p 0.4 / 0.3 / 0.3), per building, thickness 0.1 m as in the canyon |
| ground | concrete plane, 250 m × (W + 70) m |
| gNB | facade-mounted 0.6 m off the facade (as in the canyon) or kerb pole; x U(−40, 40) m; height U(6, 15) m |
| gNB side | −y, then the whole layout is mirrored y → −y with p 0.5 (gNB on +y; 8 of the 20 train_gen and 2 of the 5 val_gen scenes) |
| UEs | one line inside each sidewalk: 6 on the far sidewalk, 2 on the gNB side; x in [−85, 85] m (as in the canyon) |
| bus / truck | length, width, height each × U(0.85, 1.15) per scene |

**Blockability constraint.** For a sidewalk UE, the LOS height where it crosses a lane
depends only on the across-street fraction f: z = h − (h − 1.5) f. A bus blocks only if
z < roof − 0.3 m, so a tall gNB in a narrow street cannot be blocked at all. The
generator draws the blocker sizes and the gNB height first, then redraws the layout
(lanes, UE sidewalk y, mount) until the pre-flight lane check holds; if no layout fits,
sizes and height are redrawn (width, buildings and cross streets never are). Over 5000
seeds: gNB height median 8.2 m (p10 6.4, p90 12.5), 7.3 m median for W < 18 m and 9.9 m
for W ≥ 24 m; facade mount 79 %. **Accepted bias:** gNB heights are skewed low,
because only layouts where a bus can block the far-side LOS are kept; narrow streets
host only low gNBs.

**gNB side (mirroring).** The layout is drawn with the gNB on −y, then, with p 0.5
(the last draw, so the rest of the scene does not depend on it), mirrored y → −y as a
whole: buildings, gNB, both UE lines (6 UEs on the far sidewalk, 2 on the gNB side),
lanes and driving directions (+x vehicles then drive at −lane_y). The gNB array is not
rotated (it faces +x in every scene), so in mirrored scenes a far-side blockage moves
across the beam map in the opposite azimuth direction; without this, every training
scene would show the same sweep direction. `GEN_VERSION` 2 = the version-1 draws plus
the mirror draw (`RNG_STREAM` 1), so un-mirrored scenes are identical to version 1
and the cost and label numbers below (measured on version 1; gen_1006 is mirrored in
version 2, which reflects the geometry and leaves the cost unchanged) still apply.

**Deliberately absent:** roundabouts, open plazas, curved streets (etoile-like), and any
built-in Sionna scene (munich stays the shift-validation scene).

**Splits** (`run_plan.TRAIN_GEN`, `VAL_GEN`): `train_gen` = scenes `gen_1000`–`gen_1019`,
2 runs each (run seeds 600–639); `val_gen` = scenes `gen_2000`–`gen_2004`, 2 runs each
(700–709). Scene seeds and run seeds are disjoint from each other and from every other
split (`check_disjoint`, `beam/tests/test_procedural.py`). Training in stage 2 uses
train + train_gen; model selection uses val + val_gen + val_shift.

**Pre-flight** (`preflight_positions.py --splits train_gen,val_gen`, 60 s, exact
trajectories): all 25 scenes / 50 runs **PASS** (UE and blocker footprints on free
ground and in bounds, gNB on free ground, every far-side UE-step has a lane where a bus
can block the LOS; the check now finds the far side from the gNB's side, and counts
72 000 far-side UE-steps in every scene, mirrored or not). A 0.5 s run of mirrored
gen_1006 stores the gNB at y = +10.2, the 6 far-side UEs at −6.6, the 2 others at +7.0
and the +x vehicles at −3.0, and passes `preflight_data.py`. Negative controls FAIL as expected: UEs moved 3 m into the buildings
(UE on obstacle 56–59 % of steps; the rest are in cross streets) and a 20 m gNB
(far-side UE-steps without a blocking lane 100 %), on all 5 val_gen scenes. Geometry
unit tests (`test_procedural.py`, 6 tests, 500 seeds): deterministic, buildings never
enter the street or a cross street, vehicles fully on the road, far-side UEs and gNB on
opposite sides, 40–60 % mirrored, outward normals, valid PLY.

Top views (buildings by material with heights, lanes, sidewalks, UE lines, gNB):
`beam/figures/procedural_gen_1004_topview.png` (narrow, 12.8 m),
`procedural_gen_1006_topview.png` (21.7 m, wide sidewalks, mirrored: gNB on +y),
`procedural_gen_1018_topview.png` (28.3 m, 3 lanes, 14 m gNB).

**Cost and first label statistics (local CPU, LLVM, 6 threads, 8 UEs + 8 blockers).**
3 s runs next to the canyon (510 ms/step): gen_1004 (12.8 m) 1.26×, gen_1002 (28.6 m)
0.90×, gen_1006 0.86×, gen_1018 0.90×, gen_2002 0.83× → `PROCEDURAL_COST = 1.0`. Local
timings move by up to ±50 % with host load (one gen_2002 run measured 14× under
contention; the identical re-run, with identical outputs, was 0.83×). 10 s runs (seed
998, one run each, so only a few events):

| scene | W | gNB h | SNR-drop | LOS-lost | events | median best SNR | distinct best beams |
|---|---|---|---|---|---|---|---|
| gen_1002 | 28.6 m | 10.0 m | 8.3 % | 25.0 % | 10 | 40.3 dB | 11 |
| gen_1004 | 12.8 m | 8.2 m | 4.1 % | 37.5 % | 6 | 50.2 dB | 16 |
| gen_1015 | 21.2 m | 12.4 m | 0.9 % | 11.1 % | 1 | 53.3 dB | 11 |

(canyon train 9.1 % / 26.1 %, munich 2.5 % / 23.1 %): the generated scenes span the
prevalence range between the two built-in canyons, rather than copying the training canyon.

**Reproducibility.** The same scene + seed generated in two sessions (separate scene
caches, 6 vs 3 threads) passes `preflight_data.py --same` (discrete outputs and labels
identical, beam SNR p99 |diff| 0.00016 dB); the scene files are byte-identical.

**Kaggle.** `generate_remaining.ipynb` now defaults to `SPLITS = ['train_gen', 'val_gen']`
and runs **one generator process per GPU** (`run_plan.generate(workers=2)` on T4 x2,
worker i pinned with `CUDA_VISIBLE_DEVICES=i`; the scene cache is race-safe). Tested
locally by executing the notebook's own cells (LLVM, 2 workers, 3 short runs): PASS,
merge of the mixed-scene split PASS. Expected time: 50 runs × 6000 steps × ~135 ms
(GPU canyon, §9) × ~1.0 + ~1 min overhead ≈ 14.5 min/run → **≈ 12 h on one GPU, ≈ 6–6.5 h
with both**, i.e. one version within the 11 h budget. If the second worker does not
scale (e.g. CPU-bound on Kaggle's 4 vCPUs), the budget stops the version cleanly after
~45 runs and a second version, with the first attached as input, finishes the rest.
