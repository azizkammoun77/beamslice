# Phase 1.4 — Beam / blockage prediction models (design)

Data: `data/raw/beam/full/<split>.h5` (§9 of [phase1-data.md](phase1-data.md)): 22 runs ×
8 UEs × 60 s at 10 ms, plus 9 runs added after stage 1 (`val_shift`, `test_etoile_final`;
§4). Train/val/test_seen are the canyon; test_cars and test_etoile are unseen geometries.
Etoile has ~27 % SNR-drop positives vs ~8 % elsewhere.

## 1. Task

For each UE, at time t, from the **last 1 s of measurements (100 steps, t−99 … t)**,
predict for each horizon **h ∈ {100, 200, 300} ms** (10/20/30 steps):

| target | definition (all from unquantized ground truth) | type |
|---|---|---|
| `drop_h` | SNR-drop label (§6, `snr_drop_blockage`) at t+h | binary, primary |
| `beam_h` | best beam at t+h = argmax `beam_snr_db[t+h]` (= stored `best_beam`) | 64-way |
| `snr_h` | serving SNR at t+h: the SNR the UE will actually get on the beam held by the 20 ms SSB policy (`ssb_sweep_view(...).serving_snr_db[t+h]`, unquantized) | regression, dB, main |
| `best_snr_h` | best achievable SNR at t+h: max over the 64 beams of `beam_snr_db[t+h]`, unquantized | regression, dB, secondary |

A sample exists only if the full window and t+300 ms lie inside the run (all horizons
share the same samples). Windows never cross runs.

## 2. Inputs (only what a UE/gNB measures)

Built from `ssb_sweep_view` (20 ms sweep, held in between). Never used: positions,
`los_blocked`, blocker positions, the per-step 64-beam vector, the label at t.

Per step of the window:
- **serving SNR** (continuous monitoring of the held beam);
- **held SSB sweep**: 64 beam SNRs, refreshed every 20 ms, held in between, plus
  `time_since_sweep`;
- **serving beam index** (held best beam of the last sweep), as an integer (embedding /
  categorical) and as (az, el) codebook coordinates (index = el·8 + az).

The serving beam is chosen on the unquantized sweep (the gNB measures more finely than the
1 dB report); when ranking the reported sweep, it wins 1 dB ties.

Realism (inputs only, applied before any feature):
- **measurement floor**: a beam below the detectability threshold **−6 dB SNR**
  (≈ the SSB detection limit) is reported as **−10 dB** (one fixed "not detected" value).
  This also removes the simulator's −73 dB "no path" value from the inputs.
- **1 dB quantization** (round to the nearest dB, like 3GPP RSRP reporting).

Relative features (derived from the realistic inputs): every sweep beam minus the current
serving SNR; serving SNR minus its value 1, 5, 10, 20 steps ago; the gap between the
best and 2nd-best sweep beams.

Normalization: per-feature mean/std fit on **train only**, stored with the model and
applied unchanged to val/test.

Strides: train every **5 steps** (fewer near-duplicate windows, ~94 k samples);
val/test **every step** (~141 k samples per split). Windows are built lazily from the
per-run arrays (materialized windows would be ~4 GB per split).

## 3. Metrics (one module, identical for every model, reported per split)

Splits: **val, test_seen, test_cars, test_etoile** (stage 1), plus **val_shift** and, once
at the end, **test_etoile_final** from stage 2 on, always with the prevalence beside the
blockage numbers (etoile ~27 % vs ~8 %).

**Headline = the onset subset**: samples not in a drop at t (ground truth). Most positives
at t+h are drops already ongoing at t (mean event ~1 s ≫ h), and "still blocked" is easy
to predict; the onset subset measures real anticipation. Every table shows the onset
metrics and the onset prevalence first, with the all-samples metrics next to them.

Blockage, per horizon, on the onset subset and on all samples:
- PR-AUC with its prevalence baseline; ROC-AUC;
- **F1 and recall at the threshold fixed on val** (max F1 on val, fitted separately for
  each subset), applied unchanged to the tests;
- **recall at a 5 % false-alarm rate**: threshold set on val at FPR = 5 %; the tests
  report recall and the FPR actually reached there;
- calibration: ECE (15 equal-width bins; probabilistic models only).

Event level (the onset max-F1 threshold fixed on val, per horizon):
- **warned events**: % of drop events (maximal runs of label 1 per UE) with an alarm at
  some t in [onset − h − 200 ms, onset − h], i.e. a warning at least h ms ahead;
  events starting within the first 1.3 s of a run are excluded (no full window);
- **false alarms / UE-minute**: an alarm at t is false if no drop sample lies within
  ±200 ms of t+h; consecutive false-alarm samples count as one false alarm per started
  second. (Counting alarm episodes instead let a constant alarm score 100 % warned with
  0 false alarms; this way it costs ~60 per UE-minute.)

Beam, per horizon: top-1 and top-3 accuracy vs `beam_h`; **mean SNR loss (dB)** =
oracle best SNR − SNR of the top-1 predicted beam at t+h.

SNR regression, per horizon: MAE (dB) of `snr_h` (main) and `best_snr_h` (secondary).

Stochastic models: mean ± std over 3 seeds. Results as JSON/CSV in
`experiments/results/phase1_4/` (gitignored); summary tables here.

## 4. Protocol

| split | scene | seeds | role |
|---|---|---|---|
| train | canyon | 0–9 | fit |
| val | canyon | 100–102 | model selection, thresholds, early stopping |
| val_shift | munich | 500–505 | model selection under scene shift (stage 2 on) |
| test_seen | canyon | 200–202 | in-distribution test |
| test_cars | canyon + parked cars | 300–302 | mild-shift test |
| test_etoile | etoile | 400–402 | **seen during development** — reported, not a clean test |
| test_etoile_final | etoile | 410–412 | clean final test, evaluated **once**, at the end |

Why the two added splits: the stage-2 input decision (scene-independent inputs, §5) was
made after looking at test_etoile's stage-1 results, so test_etoile can no longer give an
unbiased final number. Selecting on val alone cannot see scene shift (val is canyon), so
a separate shift-validation scene (munich, a real city canyon unlike both the synthetic
canyon and etoile) is used for selection under shift, and fresh etoile seeds are kept
untouched as the final test.

- Train on train; every choice (features, thresholds, hyperparameters, early stopping,
  the floor/quantization parameters) on **val (and, from stage 2, val_shift) only**.
  Test splits are evaluated per finished model and never feed back into a decision;
  test_etoile_final is evaluated once, for the final models only.
- Fixed seeds everywhere; ≤ 6 CPU threads.
- Unit tests (`beam/tests/`): scrambling the future (> t) does not change the inputs at
  t; labels at t equal the ground truth at t+h; floor and quantization; normalization
  statistics depend on train only.

## 5. Model plan

Stage 1 (this stage):
1. **Baselines, no learning**
   - persistence: no drop, beam_h = current serving beam, snr_h = current serving SNR
     (constant drop score → PR-AUC = prevalence). Also an *observable-state* variant
     scoring "currently in a drop" from the realistic serving SNR vs its own causal
     reference, which shows how much of the score comes from ongoing drops;
   - beam: best beam of the last SSB sweep;
   - SNR-slope rule: drop if the serving-SNR slope over the last 100–200 ms (window and
     threshold tuned on val) is below a threshold.
2. **LightGBM** on hand-crafted features: serving-SNR slope, variance, min/max over
   50/100/200/500/1000 ms; serving − 2nd-best gap and the 2nd-best trend; sweep
   min/max/spread and number of detected beams; serving beam index; time since sweep.
   One binary model per horizon (grid: num_leaves {15, 63} × min_child_samples {50, 300},
   lr 0.05, early stopping on val, picked by val onset PR-AUC); for the beam, a binary
   re-ranker of the top-k beams of the held sweep (k = smallest of {4, 8, 12} with ≥ 99 %
   val coverage of the true future beam, else 12); L1 regressors of the SNR change
   (`snr_h` − serving now, `best_snr_h` − best sweep beam now) per horizon. 3 seeds.

Stage 2 (recipe of 2026-12-16; code `beam/model/seq.py`, `beam/model/stage2.py`):
- **Data.** Training on train (+ train_gen, the procedural canyons of
  docs/phase1-data.md §10, once generated); selection on val + val_shift (+ val_gen).
  The pipeline is built and checked on the canyon train split first, then retrained on
  train + train_gen for the final comparisons.
- **Measurement model in torch.** Each batch re-runs the realistic measurement on the raw
  per-beam SNR of the clip (20 ms SSB sweep held, serving beam = argmax of the internal
  sweep, serving SNR every step on the held beam, −6 dB detection floor, 1 dB
  quantization). Without augmentation it reproduces `data.process_run`, the targets and
  the stage-1 candidate order bit-for-bit (`beam/tests/test_model_seq.py`). This lets the
  augmentations act before the floor and quantization, where they physically happen.
- **Inputs, scene-independent.** Per 10 ms step over the 1 s window: the 64-beam sweep as an
  8 × 8 map (el × az) relative to the serving SNR (clipped to [−40, 20] dB; undetected
  beams set to −40 dB plus a detection-mask map), the serving-beam position on the grid
  (one-hot map; included per the 2026-12-16 recipe, although the stage-1 relative-only
  ablation had no absolute beam index), the serving-SNR delta, time since the last
  sweep, a new-sweep flag, top-1 minus serving. Fixed scales, no statistics fitted.
  Absolute SNR levels (sweep and serving) come back **only as an ablation** (`--absolute`).
- **Augmentation, train only.** Measurement noise N(0, σ) with σ ~ U(1, 2) dB per sample
  (every sweep entry and serving measurement independently); global SNR offset
  U(−6, 6) dB (moves what is detected; SNR targets move with it); time stretch: the clip
  replays the channel at speed U(0.8, 1.25) with the sweep kept every 20 ms of clip time,
  targets taken at real time t + h·s; dropped sweeps with p ~ U(0, 0.2) per sample.
- **Models (small, 80–130 k parameters).** GRU (per-step MLP → GRU 64); TCN (causal,
  dilations 1–32, receptive field 127 steps); **CNN + GRU** (main candidate: 2 conv
  layers 8/16 on the [3, 8, 8] map at the 20 ms SSB cadence, the skipped step's scalars
  appended, → GRU 64); a 2-layer causal Transformer only if the others beat LightGBM on val.
- **Multi-task heads.** Drop @100/200/300 ms (BCE); beam: logits over the 64 beams masked to
  the top-12 of the held sweep (cross-entropy where the true beam is a candidate, 98.4 %
  of val); SNR change: serving SNR at t+h minus serving now and best SNR at t+h minus the
  best reported beam now (Huber on dB/5). Equal loss weights.
- **Training.** AdamW (lr 2e-3, wd 1e-4), batch 512, ≤ 100 epochs of the stride-5 training
  samples (jittered), early stopping (patience 8) on the selection score at stride 5, best
  checkpoint kept. LR: linear warm-up over the first epoch, then ReduceLROnPlateau on the
  selection score (×0.5 after 3 flat epochs, floor 1e-5); pretraining (fixed epoch count,
  no selection score) uses cosine decay.
- **Tracking.** MLflow experiment `beamslice-phase1.4`, local file store `./mlruns`
  (gitignored; `/kaggle/working/mlruns` on Kaggle, merged with
  `beam/model/tracking.py merge`). One run per neural seed (hyperparameters, splits, seed,
  git commit; per-epoch train loss, LR and selection score; final metrics per split and
  horizon; best epoch; best checkpoint + config as artifacts) and one per baseline /
  LightGBM model (mean ± std over seeds). Tags: stage, inputs, train_data, pretrained.
- **GPU / Kaggle.** `stage2.py` uses the GPU when there is one (banks, batch construction
  and model on the device; the numpy draws are the same on every device, the measurement
  noise comes from the device's torch generator, so GPU runs are reproducible per device
  but not bit-identical to CPU runs). `beam/model/train_queue.py` runs specs × seeds, one
  job per GPU, under a time budget and resumable; `beam/kaggle/train_models.ipynb` runs it
  headless (beam/kaggle/README.md).
- **Pretraining (compared with / without).** Self-supervised: predict the next reported
  sweep map (relative values on detected beams + detection logits) from the window, on
  the training splits, then fine-tune everything on the targets.
- **Model selection rule (fixed before training).** Score = mean over the selection
  splits (val, val_shift, and val_gen once it exists) and the 3 horizons of the **onset
  normalized AP** (AP − prevalence) / (1 − prevalence), which makes the low-prevalence
  munich split count as much as the canyon. Used for early stopping (stride 5) and for
  choosing among models and ablations (stride 1). Thresholds are fixed on val. Event
  recall and false alarms/UE-min are reported beside every score; the bar is the
  stage-1 LightGBM retrained on the same training splits, all features and
  relative-only (`beam/model/lgb_reference.py`). test_etoile is reported separately,
  labelled "seen during development"; `data.load_split` refuses test_etoile_final
  unless called with `final=True`.
- **Then, on the winner:** split-conformal prediction calibrated on val (coverage and set
  size per split, reported as-is under shift); few-shot site adaptation (fine-tune on 1
  munich run and on 1 val_gen scene, evaluate on that scene's other runs; gain vs no
  adaptation); **final test on test_etoile_final, once, at the very end.**

## 6. Results (stage 1, 2026-12-15)

`beam/model/stage1.py` (49 min, 6 threads); full tables and every metric, including ROC-AUC,
F1, recall @ 5 % FPR, ECE and SNR MAE:
`experiments/results/phase1_4/stage1.{json,csv}` (gitignored), printed by
`beam/model/report.py`. LightGBM values are the mean over 3 seeds; the stds are ≤ 0.010
PR-AUC, ≤ 2.9 points of event recall, ≤ 2.3 false alarms/min and ≤ 1.1 points of beam top-1.
In the persistence rows, PR-AUC equals the prevalence (constant score) and the beam columns
are the last-sweep ranking (its top-1 is the persistence beam).

| model | split | h ms | onset prev | **onset PR-AUC** | all prev | all PR-AUC | events warned % | false alarms /UE-min | beam top-1 % | beam top-3 % | SNR loss dB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| persistence / last sweep | val | 100 | 0.009 | **0.009** | 0.090 | 0.090 | 0.0 | 0.00 | 91.0 | 96.6 | 0.58 |
| persistence / last sweep | val | 200 | 0.017 | **0.017** | 0.090 | 0.090 | 0.0 | 0.00 | 85.0 | 94.0 | 1.01 |
| persistence / last sweep | val | 300 | 0.024 | **0.024** | 0.090 | 0.090 | 0.0 | 0.00 | 80.3 | 92.0 | 1.37 |
| persistence / last sweep | test_seen | 100 | 0.008 | **0.008** | 0.084 | 0.084 | 0.0 | 0.00 | 91.6 | 97.0 | 0.53 |
| persistence / last sweep | test_seen | 200 | 0.014 | **0.014** | 0.084 | 0.084 | 0.0 | 0.00 | 85.9 | 94.7 | 0.92 |
| persistence / last sweep | test_seen | 300 | 0.020 | **0.020** | 0.084 | 0.084 | 0.0 | 0.00 | 81.7 | 92.9 | 1.24 |
| persistence / last sweep | test_cars | 100 | 0.006 | **0.006** | 0.067 | 0.067 | 0.0 | 0.00 | 93.8 | 97.9 | 0.41 |
| persistence / last sweep | test_cars | 200 | 0.011 | **0.011** | 0.067 | 0.067 | 0.0 | 0.00 | 89.4 | 96.3 | 0.72 |
| persistence / last sweep | test_cars | 300 | 0.016 | **0.016** | 0.067 | 0.067 | 0.0 | 0.00 | 85.9 | 94.9 | 0.98 |
| persistence / last sweep | test_etoile | 100 | 0.024 | **0.024** | 0.270 | 0.270 | 0.0 | 0.00 | 92.1 | 96.0 | 1.14 |
| persistence / last sweep | test_etoile | 200 | 0.045 | **0.045** | 0.270 | 0.270 | 0.0 | 0.00 | 86.5 | 92.7 | 2.08 |
| persistence / last sweep | test_etoile | 300 | 0.066 | **0.066** | 0.270 | 0.270 | 0.0 | 0.00 | 81.9 | 89.9 | 2.90 |
| slope_rule | val | 100 | 0.009 | **0.012** | 0.090 | 0.168 | 9.0 | 5.92 | – | – | – |
| slope_rule | val | 200 | 0.017 | **0.017** | 0.090 | 0.164 | 35.4 | 65.11 | – | – | – |
| slope_rule | val | 300 | 0.024 | **0.024** | 0.090 | 0.161 | 41.7 | 65.28 | – | – | – |
| slope_rule | test_seen | 100 | 0.008 | **0.015** | 0.084 | 0.163 | 9.9 | 4.90 | – | – | – |
| slope_rule | test_seen | 200 | 0.014 | **0.017** | 0.084 | 0.159 | 43.3 | 58.55 | – | – | – |
| slope_rule | test_seen | 300 | 0.020 | **0.024** | 0.084 | 0.153 | 45.8 | 58.51 | – | – | – |
| slope_rule | test_cars | 100 | 0.006 | **0.009** | 0.067 | 0.147 | 5.7 | 4.05 | – | – | – |
| slope_rule | test_cars | 200 | 0.011 | **0.014** | 0.067 | 0.138 | 52.9 | 57.87 | – | – | – |
| slope_rule | test_cars | 300 | 0.016 | **0.019** | 0.067 | 0.138 | 52.9 | 57.70 | – | – | – |
| slope_rule | test_etoile | 100 | 0.024 | **0.025** | 0.270 | 0.356 | 11.2 | 2.30 | – | – | – |
| slope_rule | test_etoile | 200 | 0.045 | **0.047** | 0.270 | 0.349 | 39.3 | 47.05 | – | – | – |
| slope_rule | test_etoile | 300 | 0.066 | **0.064** | 0.270 | 0.343 | 41.1 | 46.12 | – | – | – |
| lightgbm | val | 100 | 0.009 | **0.245** | 0.090 | 0.931 | 39.8 | 2.97 | 91.9 | 98.3 | 0.50 |
| lightgbm | val | 200 | 0.017 | **0.398** | 0.090 | 0.887 | 42.8 | 6.53 | 86.9 | 97.1 | 0.84 |
| lightgbm | val | 300 | 0.024 | **0.467** | 0.090 | 0.845 | 35.4 | 7.48 | 82.9 | 96.2 | 1.15 |
| lightgbm | test_seen | 100 | 0.008 | **0.192** | 0.084 | 0.926 | 46.8 | 2.04 | 92.3 | 98.4 | 0.48 |
| lightgbm | test_seen | 200 | 0.014 | **0.340** | 0.084 | 0.882 | 48.3 | 5.01 | 87.5 | 97.3 | 0.83 |
| lightgbm | test_seen | 300 | 0.020 | **0.433** | 0.084 | 0.845 | 41.4 | 6.15 | 83.7 | 96.4 | 1.13 |
| lightgbm | test_cars | 100 | 0.006 | **0.244** | 0.067 | 0.944 | 36.0 | 3.25 | 93.9 | 98.9 | 0.41 |
| lightgbm | test_cars | 200 | 0.011 | **0.330** | 0.067 | 0.907 | 47.9 | 5.75 | 89.9 | 98.1 | 0.72 |
| lightgbm | test_cars | 300 | 0.016 | **0.375** | 0.067 | 0.872 | 36.4 | 6.25 | 86.8 | 97.3 | 0.93 |
| lightgbm | test_etoile | 100 | 0.024 | **0.032** | 0.270 | 0.937 | 35.8 | 17.23 | 80.5 | 95.1 | 2.61 |
| lightgbm | test_etoile | 200 | 0.045 | **0.087** | 0.270 | 0.879 | 43.9 | 26.02 | 70.1 | 91.0 | 4.20 |
| lightgbm | test_etoile | 300 | 0.066 | **0.121** | 0.270 | 0.820 | 40.5 | 27.15 | 64.3 | 87.3 | 5.30 |

The observable-state persistence ("in a drop now", from the reported serving SNR; full
table in the JSON) reaches all-samples PR-AUC 0.57–0.88 but only the prevalence on the
onset subset: almost all of the all-samples score comes from drops already in progress.

### 6.1 Findings

- **Canyon (val, test_seen, test_cars): LightGBM anticipates part of the onsets.** Onset
  PR-AUC is 0.19–0.47, 19–42× the prevalence (ROC-AUC 0.91–0.95); about 35–48 % of drop
  events are warned at least h ahead, at 2.0–7.5 false alarms per UE-minute. test_cars
  (unseen parked cars) holds up. PR-AUC rises with h because the onset prevalence rises
  (0.6 % → 2.4 %).
- **No precursor in the serving-SNR trend; most of the warning needs the sweep.** The
  serving-SNR slope rule is at chance on every split (onset ROC-AUC 0.47–0.50): a blockage
  edge arrives within a few 10 ms steps with no measurable decline before it. The
  feature-group ablation (§6.3) refines this: serving-SNR features alone do carry some
  signal on val (onset PR-AUC 0.11 / 0.22 / 0.27, a third to a half of it from the absolute level),
  but adding the sweep doubles it (all features 0.24 / 0.40 / 0.46). The useful sweep
  information is relative (the gap to the 2nd-best beam and its trend, the serving SNR
  vs the sweep).
- **Etoile fails because the strongest features memorize location.** Onset PR-AUC is
  0.03–0.12 (1.3–1.9× prevalence, ROC-AUC 0.58), with 17–27 false alarms/min; the
  LightGBM beam re-ranker falls *below* the last sweep (top-1 64–81 % vs 82–92 %, SNR
  loss 2.6–5.3 dB vs 1.1–2.9 dB), and the SNR regressors are worse than persistence. The
  top features are absolute (the serving beam index, absolute SNR levels of the serving
  beam and the sweep). In one fixed canyon geometry they encode *where along the street*
  the UE is, and so where the buses pass and which beams are about to fail: a lookup
  that does not transfer. The ablation supports this: removing the absolute features
  costs 20–45 % of the val PR-AUC but **raises** etoile from 0.033 / 0.088 / 0.119 to
  0.069 / 0.121 / 0.159. It does not close the gap (etoile stays at 2.4–2.9× prevalence),
  and the relative sweep features alone do not transfer to etoile (1.3–1.5× prevalence),
  consistent with etoile's few reflectors changing the sweep structure.
- **Beam:** on the canyon splits LightGBM adds only +0.1–2.6 points of top-1 and +1.0–4.2
  points of top-3 over the last sweep, and 0.0–0.2 dB of SNR loss. The 20 ms sweep is
  already a strong beam predictor at these horizons.
- **SNR:** LightGBM lowers the serving-SNR MAE by 0.15–1.0 dB on the canyon splits (e.g.
  val 100 ms: 2.34 → 1.36 dB), and the best-SNR MAE by 0.18–1.0 dB.
- **False-alarm counting fix (made during stage 1, before the results above).** The first
  definition counted alarm *episodes* that did not overlap a drop. A constant alarm is
  one episode that always overlaps some drop, so it scored 100 % warned events with
  0 false alarms, and the max-F1 threshold of the "in a drop now" baseline was exactly
  that degenerate always-on alarm. Now each false-alarm sample run counts once per
  started second, so a constant alarm costs ~60 per UE-minute
  (`beam/tests/test_model_metrics.py` checks perfect, never, constant and late alarms).
  All numbers in this document use the fixed definition.

### 6.2 Event recall vs false alarms (LightGBM, seed 0)

![recall vs false alarms](../beam/figures/phase1_4_recall_vs_false_alarms.png)

Threshold swept over val-score quantiles; dot = the operating point fixed on val
(`beam/model/curves.py`, data in `stage1_recall_vs_fa.json`). Best event recall within a
false-alarm budget (read off the curves):

| split | h ms | ≤ 1 false alarm /UE-min | ≤ 5 /UE-min |
|---|---|---|---|
| val | 100 / 200 / 300 | 19 / 15 / 13 % | 41 / 25 / 26 % |
| test_seen | 100 / 200 / 300 | 28 / 26 / 15 % | 52 / 50 / 33 % |
| test_cars | 100 / 200 / 300 | 16 / 15 / 7 % | 48 / 40 / 28 % |
| test_etoile (seen in dev.) | 100 / 200 / 300 | 19 / 14 / 5 % | 22 / 19 / 12 % |

At ≤ 1 false alarm per UE-minute, LightGBM warns only 7–28 % of the canyon drops: the current
features are far from an operational early-warning signal.

### 6.3 Feature-group ablation (LightGBM, seed 0, onset PR-AUC)

Diagnostic only (`beam/model/ablation.py`), with the stage-1 hyperparameters; test_etoile
(400–402) is used here because it is now classed as seen during development.

| features | n | val 100 | val 200 | val 300 | test_etoile 100 | 200 | 300 |
|---|---|---|---|---|---|---|---|
| (onset prevalence) | | 0.009 | 0.017 | 0.024 | 0.024 | 0.045 | 0.066 |
| all | 62 | 0.241 | 0.401 | 0.464 | 0.033 | 0.088 | 0.119 |
| serving SNR only | 40 | 0.113 | 0.220 | 0.273 | 0.068 | 0.142 | 0.176 |
| serving SNR, relative only | 24 | 0.057 | 0.110 | 0.181 | 0.064 | 0.119 | 0.162 |
| sweep only (relative) | 10 | 0.066 | 0.158 | 0.262 | 0.032 | 0.065 | 0.099 |
| all relative (no absolute beam index / SNR level) | 39 | 0.133 | 0.275 | 0.371 | 0.069 | 0.121 | 0.159 |

### 6.4 Consequences for stage 2

The stage-2 plan (§5) follows from these findings: scene-independent inputs only
(absolute inputs as an ablation), model selection on val and val_shift, and a single
final test on test_etoile_final. Targets to beat on val, from the stage-1 LightGBM: onset
PR-AUC 0.25 / 0.40 / 0.47 (100 / 200 / 300 ms) at ≤ 3.0 / 6.5 / 7.5 false alarms/UE-min;
beam top-1 91.9 / 86.9 / 82.9 %. These use all features, including the absolute ones; the
relative-only LightGBM (0.13 / 0.28 / 0.37) is the fair reference for scene-independent
inputs. The val_shift references come once that split exists.

## 7. Results stage 2 (train + train_gen, 2026-12-21)

Kaggle version 2 of `beam/kaggle/train_models.ipynb` (T4 x2, torch 2.15.0+cu132, commit
`1457400`): TCN, GRU and CNN+GRU × seeds 0–2 on train + train_gen (470 000 samples at
stride 5), recipe of §5 (multi-task heads, train-only augmentation, early stopping on the
selection score: ≤ 100 epochs, patience 8), no pretraining, relative inputs only; plus the
LightGBM reference retrained on the same splits (3 seeds). Results:
`experiments/results/phase1_4/stage2_<tag>_gen.json`, `stage2_compare_gen.json`
(`beam/model/compare2.py`), MLflow experiment `beamslice-phase1.4`. A CPU re-inference of
the 9 checkpoints reproduces the GPU result files (max |Δ normalized AP| = 6·10⁻⁶), and the
local LightGBM seed-0 refit reproduces the Kaggle seed 0 (val / val_gen / val_shift 0.292 /
0.087 / 0.073). test_etoile_final was not loaded.

### 7.1 Decision: TCN

By the pre-registered rule (§5: mean onset normalized AP over val, val_gen, val_shift and
the three horizons, stride 1), the stage-2 winner is the **TCN** (130 k parameters). Its
lead is larger than the seed spread over both other models. It does **not** clear the
LightGBM bar with all features (0.1415 ± 0.0070 vs 0.1492: Δ −0.008, about one TCN seed std,
so a tie on the rule); it clears the relative-only LightGBM, the fair reference for
scene-independent inputs, by 0.05. TCN leads on val (0.325 vs 0.292); LightGBM-all leads on
val_gen (0.087 vs 0.072) and clearly on val_shift (0.068 vs 0.027) and test_etoile (dev).
TCN beats LightGBM on val, so the plan's condition for trying the small Transformer is met.

The training-data ablation (7.7) exposed a flaw in this rule. A canyon-only TCN, at chance
on every other scene, **ties** the canyon + train_gen TCN under it (0.1399 vs 0.1415).
The model kept is `tcn_gen`, on the generalization evidence. A corrected rule (geometric
mean over splits), declared after this result, is in 7.8; under it the TCN still leads
the stage-2 architectures but ties the GRU, and the canyon-only model drops to last.

| model | params | selection score | val | val_gen | val_shift | test_etoile (dev) | best epoch | epochs run |
|---|---|---|---|---|---|---|---|---|
| TCN | 130 k | **0.1415 ± 0.0070** | 0.325 | 0.072 | 0.027 | 0.043 | [30, 25, 18] | [39, 34, 27] |
| GRU | 80 k | **0.1239 ± 0.0072** | 0.273 | 0.067 | 0.032 | 0.038 | [24, 31, 54] | [33, 40, 63] |
| CNN+GRU | 114 k | **0.1128 ± 0.0023** | 0.257 | 0.052 | 0.029 | 0.021 | [12, 15, 10] | [21, 24, 19] |
| LGB all (ref.) | – | 0.1492 | 0.292 | 0.087 | 0.068 | 0.094 | – | – |
| LGB rel. (ref.) | – | 0.0913 | 0.185 | 0.059 | 0.030 | 0.046 | – | – |

| pair | Δ selection | std₁ + std₂ | beyond spread |
|---|---|---|---|
| TCN − GRU | +0.0175 | 0.0142 | yes |
| TCN − CNN+GRU | +0.0286 | 0.0094 | yes |
| GRU − CNN+GRU | +0.0111 | 0.0095 | yes |

### 7.2 Blockage, per split and horizon

Onset PR-AUC (prevalence in the third column) and normalized AP = (AP − prevalence) /
(1 − prevalence), the lift over a random score (0 = chance). Mean ± std over 3 seeds;
LightGBM = the 3-seed reference on the same training splits.

| split | h ms | prevalence | TCN | GRU | CNN+GRU | LGB all | LGB rel. |
|---|---|---|---|---|---|---|---|
| val | 100 | 0.0094 | 0.231 ± 0.022 | 0.182 ± 0.014 | 0.168 ± 0.003 | 0.151 ± 0.009 | 0.080 ± 0.006 |
| val | 200 | 0.0172 | 0.380 ± 0.039 | 0.316 ± 0.012 | 0.299 ± 0.008 | 0.342 ± 0.007 | 0.221 ± 0.008 |
| val | 300 | 0.0245 | 0.397 ± 0.036 | 0.357 ± 0.024 | 0.341 ± 0.010 | 0.417 ± 0.003 | 0.293 ± 0.002 |
| val_gen | 100 | 0.0125 | 0.066 ± 0.008 | 0.067 ± 0.002 | 0.053 ± 0.002 | 0.076 ± 0.001 | 0.055 ± 0.000 |
| val_gen | 200 | 0.0224 | 0.101 ± 0.014 | 0.093 ± 0.002 | 0.077 ± 0.005 | 0.115 ± 0.001 | 0.085 ± 0.000 |
| val_gen | 300 | 0.0308 | 0.111 ± 0.014 | 0.102 ± 0.003 | 0.090 ± 0.005 | 0.129 ± 0.001 | 0.098 ± 0.001 |
| val_shift | 100 | 0.0036 | 0.025 ± 0.007 | 0.026 ± 0.007 | 0.026 ± 0.008 | 0.042 ± 0.002 | 0.022 ± 0.000 |
| val_shift | 200 | 0.0060 | 0.035 ± 0.008 | 0.041 ± 0.013 | 0.036 ± 0.012 | 0.088 ± 0.004 | 0.036 ± 0.001 |
| val_shift | 300 | 0.0082 | 0.038 ± 0.006 | 0.046 ± 0.011 | 0.042 ± 0.016 | 0.090 ± 0.008 | 0.050 ± 0.003 |
| test_seen | 100 | 0.0081 | 0.199 ± 0.011 | 0.163 ± 0.018 | 0.160 ± 0.004 | 0.145 ± 0.003 | 0.078 ± 0.004 |
| test_seen | 200 | 0.0144 | 0.387 ± 0.024 | 0.304 ± 0.040 | 0.286 ± 0.009 | 0.283 ± 0.003 | 0.164 ± 0.004 |
| test_seen | 300 | 0.0201 | 0.437 ± 0.019 | 0.369 ± 0.039 | 0.334 ± 0.007 | 0.362 ± 0.002 | 0.205 ± 0.002 |
| test_cars | 100 | 0.0058 | 0.213 ± 0.012 | 0.161 ± 0.020 | 0.121 ± 0.016 | 0.204 ± 0.005 | 0.096 ± 0.010 |
| test_cars | 200 | 0.0109 | 0.341 ± 0.014 | 0.268 ± 0.015 | 0.225 ± 0.039 | 0.361 ± 0.005 | 0.214 ± 0.013 |
| test_cars | 300 | 0.0156 | 0.386 ± 0.007 | 0.335 ± 0.009 | 0.284 ± 0.047 | 0.403 ± 0.009 | 0.273 ± 0.003 |
| test_etoile (dev) | 100 | 0.0236 | 0.046 ± 0.006 | 0.046 ± 0.006 | 0.036 ± 0.001 | 0.071 ± 0.001 | 0.048 ± 0.000 |
| test_etoile (dev) | 200 | 0.0453 | 0.087 ± 0.012 | 0.081 ± 0.010 | 0.065 ± 0.002 | 0.143 ± 0.002 | 0.089 ± 0.002 |
| test_etoile (dev) | 300 | 0.0661 | 0.122 ± 0.014 | 0.116 ± 0.016 | 0.094 ± 0.007 | 0.188 ± 0.005 | 0.128 ± 0.003 |

| split | h ms | prevalence | TCN | GRU | CNN+GRU | LGB all | LGB rel. |
|---|---|---|---|---|---|---|---|
| val | 100 | 0.0094 | 0.224 ± 0.022 | 0.174 ± 0.014 | 0.160 ± 0.003 | 0.143 ± 0.009 | 0.072 ± 0.006 |
| val | 200 | 0.0172 | 0.369 ± 0.040 | 0.304 ± 0.012 | 0.287 ± 0.008 | 0.331 ± 0.007 | 0.208 ± 0.008 |
| val | 300 | 0.0245 | 0.382 ± 0.037 | 0.341 ± 0.024 | 0.324 ± 0.011 | 0.403 ± 0.003 | 0.275 ± 0.002 |
| val_gen | 100 | 0.0125 | 0.055 ± 0.008 | 0.055 ± 0.002 | 0.041 ± 0.002 | 0.065 ± 0.001 | 0.043 ± 0.000 |
| val_gen | 200 | 0.0224 | 0.080 ± 0.014 | 0.072 ± 0.002 | 0.056 ± 0.005 | 0.095 ± 0.001 | 0.065 ± 0.000 |
| val_gen | 300 | 0.0308 | 0.082 ± 0.015 | 0.073 ± 0.003 | 0.061 ± 0.006 | 0.102 ± 0.001 | 0.069 ± 0.001 |
| val_shift | 100 | 0.0036 | 0.021 ± 0.007 | 0.023 ± 0.007 | 0.023 ± 0.008 | 0.039 ± 0.002 | 0.018 ± 0.000 |
| val_shift | 200 | 0.0060 | 0.030 ± 0.008 | 0.036 ± 0.013 | 0.030 ± 0.012 | 0.083 ± 0.004 | 0.030 ± 0.001 |
| val_shift | 300 | 0.0082 | 0.030 ± 0.006 | 0.038 ± 0.011 | 0.034 ± 0.016 | 0.083 ± 0.008 | 0.042 ± 0.003 |
| test_seen | 100 | 0.0081 | 0.192 ± 0.012 | 0.156 ± 0.018 | 0.153 ± 0.004 | 0.139 ± 0.003 | 0.070 ± 0.004 |
| test_seen | 200 | 0.0144 | 0.378 ± 0.024 | 0.294 ± 0.041 | 0.276 ± 0.009 | 0.272 ± 0.003 | 0.152 ± 0.004 |
| test_seen | 300 | 0.0201 | 0.425 ± 0.019 | 0.356 ± 0.040 | 0.321 ± 0.007 | 0.348 ± 0.002 | 0.189 ± 0.002 |
| test_cars | 100 | 0.0058 | 0.209 ± 0.012 | 0.156 ± 0.020 | 0.116 ± 0.016 | 0.199 ± 0.005 | 0.091 ± 0.010 |
| test_cars | 200 | 0.0109 | 0.334 ± 0.014 | 0.260 ± 0.016 | 0.216 ± 0.039 | 0.354 ± 0.005 | 0.205 ± 0.013 |
| test_cars | 300 | 0.0156 | 0.376 ± 0.008 | 0.324 ± 0.009 | 0.272 ± 0.048 | 0.393 ± 0.009 | 0.261 ± 0.003 |
| test_etoile (dev) | 100 | 0.0236 | 0.023 ± 0.006 | 0.023 ± 0.006 | 0.013 ± 0.001 | 0.049 ± 0.001 | 0.025 ± 0.000 |
| test_etoile (dev) | 200 | 0.0453 | 0.044 ± 0.013 | 0.037 ± 0.011 | 0.021 ± 0.002 | 0.103 ± 0.002 | 0.045 ± 0.002 |
| test_etoile (dev) | 300 | 0.0661 | 0.060 ± 0.015 | 0.053 ± 0.017 | 0.030 ± 0.007 | 0.131 ± 0.006 | 0.066 ± 0.003 |

### 7.3 Event recall at a false-alarm budget

Descriptive curves (threshold swept on each split), then the deployable variant for the
TCN and LightGBM (all features): thresholds fixed on val for 1 and 5 false alarms/UE-min
(per seed), applied unchanged; realized false alarms/UE-min beside each recall.

| split | h ms | TCN @1 | GRU @1 | CNN+GRU @1 | LGB all @1 | LGB rel. @1 | TCN @5 | GRU @5 | CNN+GRU @5 | LGB all @5 | LGB rel. @5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| val | 100 | 14 ± 0 | 19 ± 8 | 12 ± 3 | 10 | 10 | 33 ± 4 | 31 ± 2 | 31 ± 3 | 26 | 24 |
| val | 200 | 17 ± 2 | 9 ± 2 | 10 ± 5 | 12 | 12 | 31 ± 2 | 30 ± 1 | 27 ± 3 | 27 | 23 |
| val | 300 | 6 ± 1 | 6 ± 2 | 5 ± 2 | 6 | 5 | 17 ± 1 | 20 ± 1 | 15 ± 4 | 19 | 14 |
| val_gen | 100 | 15 ± 2 | 15 ± 1 | 12 ± 1 | 13 | 13 | 17 ± 0 | 25 ± 1 | 15 ± 1 | 13 | 13 |
| val_gen | 200 | 10 ± 1 | 9 ± 1 | 6 ± 1 | 12 | 14 | 16 ± 1 | 16 ± 0 | 14 ± 2 | 14 | 14 |
| val_gen | 300 | 4 ± 1 | 3 ± 1 | 3 ± 1 | 4 | 5 | 11 ± 1 | 11 ± 1 | 8 ± 1 | 12 | 11 |
| val_shift | 100 | 10 ± 1 | 9 ± 2 | 8 ± 1 | 8 | 8 | 13 ± 0 | 23 ± 2 | 13 ± 0 | 14 | 16 |
| val_shift | 200 | 8 ± 1 | 9 ± 1 | 6 ± 0 | 10 | 11 | 13 ± 1 | 15 ± 3 | 12 ± 2 | 13 | 16 |
| val_shift | 300 | 6 ± 0 | 6 ± 1 | 6 ± 1 | 4 | 7 | 12 ± 2 | 14 ± 2 | 11 ± 0 | 15 | 14 |
| test_seen | 100 | 23 ± 5 | 28 ± 3 | 22 ± 2 | 25 | 25 | 56 ± 1 | 51 ± 2 | 50 ± 2 | 44 | 25 |
| test_seen | 200 | 23 ± 6 | 21 ± 3 | 22 ± 3 | 26 | 23 | 46 ± 1 | 46 ± 3 | 34 ± 8 | 45 | 23 |
| test_seen | 300 | 10 ± 1 | 16 ± 1 | 10 ± 2 | 10 | 11 | 33 ± 6 | 32 ± 4 | 24 ± 5 | 28 | 27 |
| test_cars | 100 | 18 ± 1 | 15 ± 3 | 15 ± 3 | 13 | 14 | 38 ± 2 | 34 ± 0 | 33 ± 1 | 31 | 24 |
| test_cars | 200 | 24 ± 3 | 18 ± 2 | 13 ± 3 | 20 | 15 | 42 ± 1 | 36 ± 2 | 36 ± 1 | 38 | 31 |
| test_cars | 300 | 9 ± 4 | 7 ± 2 | 7 ± 1 | 7 | 9 | 30 ± 7 | 34 ± 1 | 25 ± 6 | 33 | 18 |
| test_etoile (dev) | 100 | 19 ± 1 | 18 ± 2 | 18 ± 2 | 21 | 22 | 19 ± 1 | 20 ± 1 | 20 ± 1 | 21 | 22 |
| test_etoile (dev) | 200 | 10 ± 3 | 8 ± 4 | 7 ± 2 | 20 | 18 | 20 ± 0 | 20 ± 2 | 18 ± 2 | 23 | 22 |
| test_etoile (dev) | 300 | 6 ± 2 | 3 ± 1 | 3 ± 1 | 6 | 9 | 10 ± 1 | 13 ± 2 | 8 ± 1 | 17 | 16 |

| split | h ms | TCN recall @ val-1 | FA/min | LGB all @ val-1 | FA/min | TCN recall @ val-5 | FA/min | LGB all @ val-5 | FA/min |
|---|---|---|---|---|---|---|---|---|---|
| val | 100 | 14 ± 0 | 0.1 ± 0.1 | 10 | 0.0 | 33 ± 4 | 1.4 ± 0.3 | 26 | 2.0 |
| val | 200 | 17 ± 2 | 0.8 ± 0.1 | 12 | 0.6 | 31 ± 2 | 2.8 ± 0.3 | 27 | 2.1 |
| val | 300 | 6 ± 1 | 0.7 ± 0.2 | 6 | 0.5 | 17 ± 1 | 3.2 ± 0.4 | 19 | 3.1 |
| val_gen | 100 | 13 ± 1 | 0.4 ± 0.2 | 12 | 0.1 | 24 ± 2 | 3.2 ± 0.7 | 24 | 3.3 |
| val_gen | 200 | 13 ± 0 | 2.1 ± 0.3 | 12 | 0.7 | 20 ± 2 | 5.7 ± 0.4 | 19 | 3.1 |
| val_gen | 300 | 7 ± 1 | 2.1 ± 0.2 | 8 | 1.6 | 15 ± 1 | 6.6 ± 0.2 | 15 | 5.6 |
| val_shift | 100 | 8 ± 1 | 0.4 ± 0.1 | 7 | 0.0 | 13 ± 1 | 2.0 ± 0.3 | 21 | 1.9 |
| val_shift | 200 | 11 ± 1 | 1.4 ± 0.3 | 7 | 0.4 | 13 ± 1 | 3.6 ± 0.6 | 13 | 2.0 |
| val_shift | 300 | 6 ± 0 | 0.9 ± 0.1 | 3 | 0.6 | 11 ± 1 | 3.1 ± 0.6 | 9 | 2.3 |
| test_seen | 100 | 20 ± 1 | 0.4 ± 0.1 | 23 | 0.3 | 44 ± 3 | 1.0 ± 0.2 | 33 | 1.3 |
| test_seen | 200 | 26 ± 3 | 0.8 ± 0.0 | 21 | 0.7 | 41 ± 1 | 2.1 ± 0.3 | 35 | 2.3 |
| test_seen | 300 | 9 ± 3 | 0.6 ± 0.1 | 11 | 0.5 | 25 ± 3 | 2.3 ± 0.3 | 27 | 3.0 |
| test_cars | 100 | 16 ± 1 | 0.1 ± 0.1 | 10 | 0.0 | 34 ± 0 | 1.1 ± 0.2 | 28 | 1.3 |
| test_cars | 200 | 21 ± 2 | 0.7 ± 0.0 | 11 | 0.4 | 36 ± 2 | 1.9 ± 0.1 | 29 | 1.0 |
| test_cars | 300 | 8 ± 3 | 0.5 ± 0.1 | 3 | 0.3 | 17 ± 1 | 2.1 ± 0.4 | 20 | 2.0 |
| test_etoile (dev) | 100 | 13 ± 2 | 0.2 ± 0.1 | 14 | 0.0 | 22 ± 1 | 0.9 ± 0.6 | 26 | 1.1 |
| test_etoile (dev) | 200 | 13 ± 1 | 1.2 ± 0.2 | 17 | 0.1 | 20 ± 0 | 3.0 ± 0.4 | 23 | 1.4 |
| test_etoile (dev) | 300 | 6 ± 2 | 1.0 ± 0.2 | 4 | 0.2 | 13 ± 1 | 5.6 ± 0.9 | 17 | 4.1 |

At a fixed val threshold the false-alarm rate roughly doubles on the generated scenes
(val_gen 2.1 instead of 0.8 FA/min at 200 ms) and warns only 7–13 % of their drops at the
1 FA/min point. The models differ by less than the seed spread on many event rows: the
ranking by the selection score does not carry over to the strict low-false-alarm end.

### 7.4 Beam re-ranking and SNR

| split | h ms | TCN top-1 / top-3 | GRU top-1 / top-3 | CNN+GRU top-1 / top-3 | TCN MAE serv. / best | GRU MAE serv. / best | CNN+GRU MAE serv. / best |
|---|---|---|---|---|---|---|---|
| val | 100 | 89.2 / 98.1 | 89.3 / 98.0 | 89.5 / 98.2 | 1.76 / 1.70 | 1.82 / 1.73 | 1.75 / 1.70 |
| val | 200 | 84.9 / 97.1 | 84.7 / 96.8 | 85.2 / 97.1 | 2.67 / 2.64 | 2.73 / 2.67 | 2.70 / 2.67 |
| val | 300 | 81.2 / 96.2 | 80.9 / 95.9 | 81.7 / 96.2 | 3.50 / 3.46 | 3.57 / 3.52 | 3.57 / 3.55 |
| val_gen | 100 | 82.6 / 95.6 | 83.8 / 95.7 | 82.5 / 95.8 | 2.70 / 2.66 | 2.96 / 2.84 | 2.73 / 2.68 |
| val_gen | 200 | 75.9 / 92.8 | 76.8 / 92.9 | 75.8 / 93.1 | 3.94 / 3.91 | 4.03 / 3.93 | 3.90 / 3.87 |
| val_gen | 300 | 70.8 / 90.5 | 71.5 / 90.5 | 70.8 / 90.9 | 4.89 / 4.84 | 4.90 / 4.81 | 4.86 / 4.82 |
| val_shift | 100 | 81.0 / 95.7 | 84.2 / 96.0 | 79.9 / 95.8 | 1.17 / 1.10 | 1.16 / 1.05 | 1.16 / 1.10 |
| val_shift | 200 | 75.8 / 93.5 | 77.8 / 93.5 | 74.7 / 93.7 | 1.59 / 1.53 | 1.57 / 1.46 | 1.59 / 1.53 |
| val_shift | 300 | 71.4 / 91.8 | 72.8 / 91.4 | 70.3 / 92.1 | 1.96 / 1.89 | 1.94 / 1.83 | 1.96 / 1.90 |
| test_seen | 100 | 89.8 / 98.4 | 90.1 / 98.2 | 90.1 / 98.4 | 1.92 / 1.87 | 1.99 / 1.92 | 1.92 / 1.88 |
| test_seen | 200 | 85.8 / 97.4 | 85.6 / 97.0 | 85.9 / 97.3 | 2.88 / 2.85 | 2.90 / 2.86 | 2.88 / 2.86 |
| test_seen | 300 | 82.5 / 96.5 | 82.0 / 96.1 | 82.6 / 96.5 | 3.69 / 3.65 | 3.70 / 3.65 | 3.69 / 3.68 |
| test_cars | 100 | 92.0 / 98.7 | 92.0 / 98.4 | 92.0 / 98.7 | 1.54 / 1.49 | 1.64 / 1.54 | 1.55 / 1.50 |
| test_cars | 200 | 88.7 / 98.0 | 88.2 / 97.5 | 88.5 / 98.0 | 2.24 / 2.23 | 2.31 / 2.25 | 2.27 / 2.24 |
| test_cars | 300 | 86.0 / 97.3 | 85.0 / 96.7 | 85.7 / 97.4 | 2.84 / 2.83 | 2.92 / 2.86 | 2.89 / 2.88 |
| test_etoile (dev) | 100 | 80.6 / 88.3 | 82.6 / 89.5 | 82.2 / 89.8 | 2.89 / 2.88 | 3.68 / 3.66 | 2.99 / 2.95 |
| test_etoile (dev) | 200 | 75.7 / 84.9 | 76.9 / 86.0 | 76.9 / 86.7 | 4.05 / 4.05 | 4.76 / 4.73 | 4.11 / 4.11 |
| test_etoile (dev) | 300 | 72.2 / 82.3 | 72.5 / 83.2 | 72.8 / 83.7 | 5.03 / 5.02 | 5.68 / 5.64 | 5.08 / 5.09 |

Beam and SNR heads are close across architectures: top-1 within 2 points except on
val_shift, where GRU leads by 2–4 points; SNR MAE within 0.1 dB except GRU on test_etoile
(+0.7 dB). The drop head is what separates the models.

### 7.5 Cost (CPU)

Median latency per call of the full step: realistic measurement + per-step features over
the 1 s window + model (`compare2.latency`, WSL on this PC, batch = UEs served together).

| model | params | 1 thr, 1 UEs | 1 thr, 8 UEs | 1 thr, 64 UEs | 4 thr, 1 UEs | 4 thr, 8 UEs | 4 thr, 64 UEs | per UE @ 64 UEs, 1 thr |
|---|---|---|---|---|---|---|---|---|
| TCN | 130 k | 1.6 (2.5) | 5.9 (8.0) | 36.9 (44.9) | 1.8 (3.7) | 3.6 (5.3) | 14.5 (19.8) | 0.58 |
| GRU | 80 k | 2.0 (3.1) | 4.5 (5.8) | 23.1 (28.4) | 2.6 (4.3) | 4.0 (6.0) | 14.4 (16.5) | 0.36 |
| CNN+GRU | 114 k | 1.9 (3.1) | 6.2 (7.7) | 38.7 (44.0) | 1.9 (3.4) | 4.5 (6.2) | 19.0 (21.2) | 0.60 |

The TCN needs 1.6 ms for one UE and 0.6 ms per UE in a batch of 64 (37 ms single-thread,
15 ms with 4 threads). That fits a near-RT loop of 20 ms–1 s for 64 UEs, and a 10 ms loop
up to ~8 UEs single-threaded or roughly 30–40 with 4 threads. The feature step rebuilds the whole
window each call; an incremental implementation in the xApp would cost less.

### 7.6 Generalization: test_etoile (dev) — reported, not used to choose

Chance level is normalized AP 0 and onset ROC-AUC 0.5. On test_etoile (seen during
development) TCN reaches normalized AP 0.023 / 0.044 / 0.060 and ROC-AUC 0.666 / 0.664 /
0.662 (100 / 200 / 300 ms): above chance, but far below the canyon splits (val ROC-AUC
0.92 / 0.91 / 0.90). val_shift (munich) is similar (ROC-AUC 0.79 / 0.78 / 0.75, normalized
AP 0.02–0.03). LightGBM with absolute features transfers better to both (test_etoile
ROC-AUC 0.69–0.70, normalized AP 0.05–0.13; val_shift ROC-AUC 0.82–0.85, normalized AP
0.04–0.08), the opposite of the stage-1 finding
on canyon-only training (§6.3).

### 7.7 Ablation: does train_gen help?

Same TCN recipe and schedule, trained on train (canyon) only, selection and evaluation
splits unchanged (tag `tcn_canyon`). Seed 0 ran locally on the CPU, seeds 1–2 on Kaggle
(version 3, T4); device changes only the noise realization, not the recipe.

| split | metric (100 / 200 / 300 ms) | canyon only (3 seeds) | train + train_gen (3 seeds) |
|---|---|---|---|
| val | norm. AP | 0.314 / 0.450 / 0.475 (std ≤ 0.021) | 0.224 / 0.369 / 0.382 (std ≤ 0.040) |
| val | ROC-AUC | 0.931 / 0.925 / 0.916 (std ≤ 0.006) | 0.918 / 0.913 / 0.898 (std ≤ 0.007) |
| val_gen | norm. AP | 0.001 / 0.000 / -0.001 (std ≤ 0.001) | 0.055 / 0.080 / 0.082 (std ≤ 0.015) |
| val_gen | ROC-AUC | 0.559 / 0.529 / 0.509 (std ≤ 0.019) | 0.817 / 0.787 / 0.766 (std ≤ 0.012) |
| val_shift | norm. AP | 0.004 / 0.007 / 0.008 (std ≤ 0.007) | 0.021 / 0.030 / 0.030 (std ≤ 0.008) |
| val_shift | ROC-AUC | 0.555 / 0.546 / 0.543 (std ≤ 0.019) | 0.787 / 0.775 / 0.754 (std ≤ 0.017) |
| test_etoile (dev) | norm. AP | -0.003 / -0.004 / -0.003 (std ≤ 0.002) | 0.023 / 0.044 / 0.060 (std ≤ 0.015) |
| test_etoile (dev) | ROC-AUC | 0.468 / 0.468 / 0.474 (std ≤ 0.012) | 0.666 / 0.664 / 0.662 (std ≤ 0.028) |
| val / val_gen / val_shift | beam top-1 @ 100 ms | 89.9 / 44.1 / 58.7 % | 89.2 / 82.6 / 81.0 % |
| — | best epoch (of run) | [12, 28, 36] of [21, 37, 45] | [30, 25, 18] of [39, 34, 27] |
| — | **selection score (pre-registered)** | **0.1399 ± 0.0045** | **0.1415 ± 0.0070** |

**Under the pre-registered rule the two training sets tie** (Δ 0.0016, a fraction of the
seed spread). **The generalization evidence favours train + train_gen without ambiguity.**
Trained on the canyon alone, the TCN is at chance on every other scene, on every seed:
ROC-AUC 0.47–0.56 and normalized AP ≤ 0.008 on val_gen, val_shift and test_etoile (dev).
Its beam re-ranking also collapses there (top-1 44 % on val_gen vs 83 %). It fits the canyon
better (val normalized AP +0.08–0.09), and that alone makes up its whole selection score.
train_gen is what makes off-canyon skill possible (ROC-AUC 0.75–0.82). **The model kept is
`tcn_gen`.**

### 7.8 Flaw in the selection rule, and a corrected rule (declared after this result)

**Flaw.** The pre-registered score is the arithmetic mean of onset normalized AP over val,
val_gen and val_shift. Those values differ by an order of magnitude: about 0.3–0.4 on the
canyon, 0.05–0.09 on the generated scenes and 0.02–0.07 on munich. So the mean is set
almost entirely by val. A model can trade *all* off-canyon skill for a few points on val and
keep its score: tcn_canyon gains 0.088 on val and loses 0.072 + 0.021 elsewhere, which moves
the mean by only −0.0016. The rule is nearly blind to the generalization it was meant to select for.

**Corrected rule** — a change made on 2026-12-22, **after** seeing this result, for future
decisions; the decisions above stay recorded under the pre-registered rule. Score = the
**geometric mean over the selection splits of the per-split onset normalized AP** (mean over
the 3 horizons), each floored at 0.001:

- it is scale-free, so a relative change on any split counts the same, whatever that
  split's level;
- a split at chance drives the score towards 0 (the floor makes the penalty finite and the
  same for every chance-level split);
- it needs no reference model.

The worst split is reported beside it as a diagnostic. It isn't the score, because one
small, noisy split (munich: 6 runs, seed std ≈ 0.01) would decide alone. Normalizing each
split by a reference model (e.g. the relative-only LightGBM) was rejected: it makes the
score depend on the reference's own noise and choices.

Ranking of every model under each rule (`compare2.py --rules`; LightGBM: 3-seed means):

| model | training data | val | val_gen | val_shift | pre-registered (mean) | **corrected (geometric mean)** | worst split |
|---|---|---|---|---|---|---|---|
| lgb_all | train + train_gen (ref.) | 0.292 | 0.087 | 0.068 | 0.1492 | **0.1202** | 0.0682 |
| tcn_gen | train + train_gen | 0.325 | 0.072 | 0.027 | 0.1415 ± 0.0070 | **0.0848 ± 0.0074** | 0.0270 ± 0.0069 |
| gru_gen | train + train_gen | 0.273 | 0.067 | 0.032 | 0.1239 ± 0.0072 | **0.0830 ± 0.0099** | 0.0322 ± 0.0101 |
| cnngru_gen | train + train_gen | 0.257 | 0.052 | 0.029 | 0.1128 ± 0.0023 | **0.0717 ± 0.0097** | 0.0290 ± 0.0118 |
| lgb_relative_only | train + train_gen (ref.) | 0.185 | 0.059 | 0.030 | 0.0913 | **0.0690** | 0.0301 |
| tcn_canyon | train (canyon) | 0.413 | 0.000 | 0.006 | 0.1399 ± 0.0045 | **0.0124 ± 0.0039** | 0.0002 ± 0.0003 |

Under the corrected rule the canyon-only TCN drops from a tie to last (0.012, vs 0.085).
LightGBM with all features ranks first by a margin larger than any seed spread. TCN and
GRU tie (0.085 ± 0.007 vs 0.083 ± 0.010); both beat CNN+GRU and the relative-only LightGBM
by about one to two seed stds. Two consequences:
(a) among the stage-2 architectures, the TCN choice (§7.1) holds but is no longer clear-cut
against the GRU;
(b) the absolute-input LightGBM is the strongest model on generalization, so absolute inputs
are not the liability §5 assumed.
From now on, early stopping and model selection should use the corrected score; this needs
a code change in `stage2.selection_score`, which hasn't been made yet.

### 7.9 Why CNN+GRU underperforms

![stage-2 learning curves](../beam/figures/phase1_4_stage2_learning_curves.png)

| model | best epoch | train loss at best / last | val_gen at best | val_gen max (epoch) | val_gen last 5 epochs | s/epoch (T4) |
|---|---|---|---|---|---|---|
| TCN | [30, 25, 18] | 0.787 / 0.769 | 0.073 | 0.083 ([14, 19, 25]) | 0.071 | 34 |
| GRU | [24, 31, 54] | 0.810 / 0.798 | 0.067 | 0.079 ([23, 39, 45]) | 0.064 | 17 |
| CNN+GRU | [12, 15, 10] | 0.805 / 0.770 | 0.053 | 0.061 ([8, 5, 4]) | 0.048 | 42 |

CNN+GRU reaches TCN's final training loss (0.770) in fewer epochs (≈ 21 vs ≈ 33), but its val_gen score peaks
at epochs 4–8 (0.061) and decays to 0.048, and early stopping keeps epochs 10–15. It fits
the training scenes fastest and transfers worst: an over-fitting, not an under-fitting,
problem. A likely cause (a hypothesis, not isolated here) is the inductive bias: convolving the 8×8 beam map makes the
features depend on *where* on the beam grid the blockage pattern moves, which is set by the
scene geometry (gNB side, height, street width) rather than by the blockage itself; the
TCN's per-step MLP over the relative map and the scalar drop state transfers better. Its
map is seen at 20 ms (the skipped steps' scalars are appended), which may also cost some of
the fast serving-SNR dynamics. The gap is
3 seed stds on the selection score and is consistent over all three seeds.

### 7.10 Next steps (priority order)

1. **Adopt the corrected rule in the code** (`stage2.selection_score` for early stopping,
   `compare2.py` for selection), and re-select the stopping epoch where it changes the
   outcome. It is a cheap and necessary precondition for every comparison below, which
   would otherwise reward canyon fit over transfer.
2. **TCN with absolute inputs** (`--absolute`, × 3 seeds, one Kaggle version). Under the
   corrected rule the absolute-feature LightGBM leads clearly (0.120 vs 0.085), mostly on
   munich (0.068 vs 0.027). This is the most direct test of whether the inputs, rather than
   the architecture, limit transfer.
3. **Open-area scene types in train_gen.** Scene diversity is the one lever with a measured
   large effect (7.7: chance → ROC-AUC 0.75–0.82 on unseen scenes). Decide first: the new
   types must differ from etoile (roundabouts and open plazas stay excluded, §10 of
   phase1-data.md), or test_etoile_final stops being an unseen-scene test. Generation
   ≈ 6 h on Kaggle with 2 GPUs.
4. **Self-supervised pretraining** (`--pretrain N`): the pre-registered with/without
   comparison. It targets the over-fitting of 7.9, and it is cheap; best run on step 3's
   data.
5. **Few-shot site adaptation on munich** (`beam/model/adapt.py`): how much of the munich gap
   one run of site data closes. It is reported beside the selection, never used for it,
   because munich is a selection split.
6. **Augmentation ablation** (`--aug-off`, 4 parts × 3 seeds): diagnostic; it helps only if a
   part turns out harmful.
7. **Conformal calibration** (`beam/model/conformal.py`, on val) once, on the final model,
   before test_etoile_final. Expect under-coverage on new scenes, given the val → shift
   false-alarm drift of 7.3.

### 7.11 End-to-end: proactive beam switching (standard metric for every model)

`beam/model/proactive.py`, also run by `compare2.py` for every model compared. Per UE,
10 ms steps; served SNR = true SNR of the beam in use.

- **Reactive baseline:** the dataset's serving beam, the best beam of the latest SSB sweep
  (20 ms); it switches only after a sweep has measured the change.
- **Proactive:** an alarm at t (threshold fixed on val for 1 or 5 FA/UE-min, horizon h)
  switches to the model's predicted best beam at t+h (top-1 of the re-ranking head;
  LightGBM, which has no beam head, takes the best held-sweep beam other than the serving
  one), from t+1 through t+h; otherwise reactive.
- **Outage:** served SNR below R(t) − 10 dB, R the blockage label's reference.
  **Oracle:** the true best beam at every step, the ceiling of any beam-switching policy.

h = 100 ms shown; 200 and 300 ms are in `proactive_gen.json` and gain on no split either. Avoided = % of reactive outage events with no proactive outage step.

| split | reactive outage ms/UE-min | policy | outage events avoided % | SNR gain in blockage dB | SNR change outside dB | outage saved ms/UE-min |
|---|---|---|---|---|---|---|
| val | 5428 | oracle | 34.8 | +0.11 | +0.02 | +45 |
| | | TCN @ val-1 | 0.0 ± 0.0 | -0.35 ± 0.09 | -0.06 ± 0.01 | -137 ± 13 |
| | | TCN @ val-5 | 1.5 ± 0.6 | -0.31 ± 0.02 | -0.09 ± 0.01 | -219 ± 15 |
| | | LGB all @ val-1 | 1.3 | -7.70 | -0.07 | -168 |
| | | LGB all @ val-5 | 1.8 | -8.63 | -0.17 | -397 |
| val_gen | 5156 | oracle | 39.6 | +0.14 | +0.03 | +75 |
| | | TCN @ val-1 | 0.4 ± 0.1 | -0.83 ± 0.15 | -0.09 ± 0.01 | -240 ± 18 |
| | | TCN @ val-5 | 0.6 ± 0.1 | -1.06 ± 0.11 | -0.16 ± 0.00 | -414 ± 11 |
| | | LGB all @ val-1 | 0.2 | -5.31 | -0.14 | -328 |
| | | LGB all @ val-5 | 0.9 | -6.12 | -0.27 | -688 |
| val_shift | 1593 | oracle | 49.7 | +0.28 | +0.02 | +37 |
| | | TCN @ val-1 | 0.0 ± 0.0 | -1.71 ± 0.15 | -0.03 ± 0.00 | -91 ± 11 |
| | | TCN @ val-5 | 0.5 ± 0.2 | -1.70 ± 0.24 | -0.06 ± 0.00 | -160 ± 9 |
| | | LGB all @ val-1 | 0.0 | -3.19 | -0.03 | -80 |
| | | LGB all @ val-5 | 2.1 | -4.10 | -0.08 | -258 |
| test_seen | 5072 | oracle | 35.3 | +0.11 | +0.02 | +42 |
| | | TCN @ val-1 | 0.0 ± 0.0 | -0.34 ± 0.04 | -0.06 ± 0.01 | -132 ± 17 |
| | | TCN @ val-5 | 0.2 ± 0.3 | -0.35 ± 0.04 | -0.09 ± 0.00 | -192 ± 5 |
| | | LGB all @ val-1 | 0.5 | -6.62 | -0.09 | -178 |
| | | LGB all @ val-5 | 1.6 | -7.46 | -0.17 | -373 |
| test_cars | 4070 | oracle | 34.3 | +0.15 | +0.01 | +26 |
| | | TCN @ val-1 | 0.0 ± 0.0 | -0.57 ± 0.11 | -0.04 ± 0.01 | -106 ± 14 |
| | | TCN @ val-5 | 0.2 ± 0.4 | -0.58 ± 0.06 | -0.06 ± 0.00 | -181 ± 13 |
| | | LGB all @ val-1 | 0.0 | -8.21 | -0.06 | -126 |
| | | LGB all @ val-5 | 0.7 | -9.28 | -0.15 | -311 |
| test_etoile (dev) | 16257 | oracle | 3.5 | +0.21 | +0.03 | +44 |
| | | TCN @ val-1 | 0.0 ± 0.0 | -6.21 ± 0.48 | -0.24 ± 0.04 | -378 ± 61 |
| | | TCN @ val-5 | 0.0 ± 0.0 | -7.97 ± 0.28 | -0.41 ± 0.01 | -670 ± 6 |
| | | LGB all @ val-1 | 0.0 | -4.93 | -0.15 | -260 |
| | | LGB all @ val-5 | 0.0 | -7.35 | -0.48 | -780 |

**Findings.**
- **Proactive switching loses against the reactive baseline on every split, both budgets,
  every horizon** (at 100 ms: outage +80 to +780 ms/UE-min, SNR −0.3 to −9 dB during
  blockages).
  The predicted beam is held for h steps, while the reactive rule re-tracks the best beam
  every 20 ms; any wrong prediction costs.
- **The ceiling is small.** A labelled blockage is a drop of the best beam itself, so no
  beam of this cell avoids it. Even the oracle gains only +0.1 to +0.3 dB in blockages and
  saves 26–75 ms/UE-min out of 1600–16000 (≤ 2.3 %). Its "avoided" events (35–50 %;
  3.5 % on etoile) are short stale-beam outages of a few steps.
- **This metric cannot show the value of drop prediction in this simulator.** The reactive
  baseline is near-oracle because its sweep is every 20 ms on the unquantized channel. The
  value of a drop warning has to come from an action that a beam switch inside one cell
  cannot provide: rate/MCS back-off, buffering, or a switch to another cell/TRP. Each needs
  either a link-level model or multi-cell data.
- The metric stays in `compare2.py` as a guard (a model must not lose here), with the
  oracle beside it.

**Conclusion.** Within one cell, a drop of the best beam cannot be avoided by beam
switching: every beam is below the threshold. The 20 ms reactive tracking is near-oracle
(≤ 2.3 % of outage time saved by a perfect beam choice). The value of the drop warning is
therefore in other actions:

1. **The phase-2 slicing xApp:** pre-transmit and prioritise URLLC traffic before the
   outage, packet duplication, rate adaptation.
2. **Multi-cell:** a proactive handover, or dual connectivity, to a second gNB that sees
   the UE from a different angle.
3. **Measurement overhead reduction:** sweeping less often with a beam predictor, the
   actual goal of 3GPP BM-Case2.

**Next steps for the end-to-end metric.**

1. **Reduced sweep** (local, next): with the beam predictor, sweep every 40 / 80 / 160 ms
   instead of 20 ms. Report beam top-1 and SNR loss vs the oracle, and the sweep overhead
   saved, compared with the reactive baseline at the same sweep period.
2. **Two-gNB scenario** (later): a second gNB on the other side of the street or at
   another corner, so that blockage avoidance by handover becomes measurable.

### 7.12 Reduced sweep: beam choice with fewer SSB sweeps (measurement overhead)

`beam/model/reduced_sweep.py`, also run by `compare2.py` for every neural model. The full
64-beam sweep runs every P = 20 / 40 / 80 / 160 ms instead of 20 ms; the measurements are
rebuilt from the raw channel with that period (held sweep, serving beam, observable drop
state); the serving-beam SNR is still monitored every 10 ms. At each 10 ms step:

- **reactive@P:** the best beam of the latest sweep;
- **TCN@P (zero-shot):** top-1 of the TCN's re-ranking head for 100 ms (its shortest
  horizon), from its inputs at period P. The TCN was trained with 20 ms sweeps (and 20 %
  dropped sweeps) and has no "best beam now" head, so this is a lower bound for a beam
  predictor trained for reduced sweeps;
- **oracle:** the true best beam. SNR loss = oracle SNR − served SNR.

TCN: tcn_gen, 3 seeds. Re-inference at 20 ms reproduces the cached predictions exactly.

| split | sweep ms | overhead saved | reactive top-1 % | TCN top-1 % | reactive SNR loss dB | TCN SNR loss dB | reactive p95 dB | TCN p95 dB |
|---|---|---|---|---|---|---|---|---|
| val | 20 | 0 % | 99.5 | 94.2 ± 0.5 | 0.03 | 0.16 ± 0.01 | 0.00 | 0.09 ± 0.06 |
|  | 40 | 50 % | 98.4 | 93.6 ± 0.5 | 0.10 | 0.20 ± 0.01 | 0.00 | 0.19 ± 0.07 |
|  | 80 | 75 % | 96.7 | 92.1 ± 0.4 | 0.21 | 0.26 ± 0.01 | 0.00 | 0.54 ± 0.12 |
|  | 160 | 88 % | 93.5 | 88.8 ± 0.4 | 0.43 | 0.41 ± 0.03 | 0.58 | 1.33 ± 0.24 |
| val_gen | 20 | 0 % | 99.3 | 89.9 ± 0.9 | 0.04 | 0.33 ± 0.03 | 0.00 | 1.45 ± 0.32 |
|  | 40 | 50 % | 98.0 | 88.7 ± 1.0 | 0.12 | 0.40 ± 0.03 | 0.00 | 1.89 ± 0.34 |
|  | 80 | 75 % | 95.8 | 86.3 ± 1.2 | 0.26 | 0.54 ± 0.04 | 0.00 | 2.81 ± 0.49 |
|  | 160 | 88 % | 91.9 | 81.6 ± 1.6 | 0.53 | 0.84 ± 0.08 | 1.69 | 5.05 ± 0.87 |
| val_shift | 20 | 0 % | 99.4 | 85.5 ± 1.5 | 0.03 | 0.44 ± 0.07 | 0.00 | 2.76 ± 0.45 |
|  | 40 | 50 % | 98.5 | 84.3 ± 1.6 | 0.07 | 0.50 ± 0.08 | 0.00 | 3.07 ± 0.45 |
|  | 80 | 75 % | 96.7 | 81.6 ± 1.7 | 0.17 | 0.63 ± 0.09 | 0.00 | 3.77 ± 0.41 |
|  | 160 | 88 % | 93.8 | 76.9 ± 2.3 | 0.33 | 0.89 ± 0.14 | 0.35 | 5.36 ± 0.87 |
| test_seen | 20 | 0 % | 99.5 | 94.5 ± 0.5 | 0.03 | 0.14 ± 0.01 | 0.00 | 0.06 ± 0.05 |
|  | 40 | 50 % | 98.6 | 93.8 ± 0.5 | 0.08 | 0.17 ± 0.01 | 0.00 | 0.12 ± 0.06 |
|  | 80 | 75 % | 96.8 | 92.1 ± 0.7 | 0.19 | 0.24 ± 0.01 | 0.00 | 0.37 ± 0.10 |
|  | 160 | 88 % | 93.9 | 88.9 ± 0.9 | 0.38 | 0.37 ± 0.01 | 0.27 | 1.01 ± 0.18 |
| test_cars | 20 | 0 % | 99.6 | 95.6 ± 0.4 | 0.02 | 0.12 ± 0.01 | 0.00 | 0.00 ± 0.00 |
|  | 40 | 50 % | 98.9 | 95.0 ± 0.4 | 0.06 | 0.15 ± 0.01 | 0.00 | 0.02 ± 0.02 |
|  | 80 | 75 % | 97.8 | 93.7 ± 0.5 | 0.14 | 0.20 ± 0.01 | 0.00 | 0.21 ± 0.10 |
|  | 160 | 88 % | 95.6 | 91.3 ± 0.6 | 0.30 | 0.32 ± 0.01 | 0.00 | 0.62 ± 0.13 |
| test_etoile (dev) | 20 | 0 % | 99.4 | 84.9 ± 1.2 | 0.08 | 2.35 ± 0.11 | 0.00 | 17.25 ± 0.12 |
|  | 40 | 50 % | 98.5 | 84.2 ± 1.3 | 0.20 | 2.46 ± 0.13 | 0.00 | 17.72 ± 0.22 |
|  | 80 | 75 % | 97.0 | 82.8 ± 1.4 | 0.41 | 2.64 ± 0.15 | 0.00 | 18.63 ± 0.57 |
|  | 160 | 88 % | 94.3 | 79.7 ± 1.9 | 0.81 | 3.06 ± 0.20 | 0.31 | 20.91 ± 0.96 |

**Findings.**
- **The reactive baseline degrades gracefully.** At 160 ms (88 % of the sweep overhead
  saved) it keeps 92–94 % top-1 and loses 0.3–0.5 dB on the selection splits (0.8 dB on
  etoile). The channel's best beam changes slowly at these speeds.
- **The zero-shot TCN is worse than reactive on top-1 and p95 loss at every period, on
  every split.** On the selection splits, top-1 is 4.7–17 points lower. Mean loss ties
  only at 160 ms on val, test_seen and test_cars (0.41 vs 0.43, 0.37 vs 0.38, 0.32 vs
  0.30 dB); on val_gen and val_shift it is worse at every period. Reason: its beam head predicts the best beam 100 ms ahead among the top-12 of
  the held sweep, not the best beam now.
- **What a predictor would need to beat reactive:** a "best beam now" head (h = 0) trained
  with a random sweep period (20–160 ms) as augmentation, so that it uses the 10 ms
  serving-SNR trace between sweeps. That is a GPU run (Kaggle); the metric is ready for it.

### 7.13 Multi-UE model (network-side): per-UE TCN + cross-UE attention

`stage2.py --model tcnx`. Each UE's window goes through the TCN encoder (same as `tcn`).
Then one attention block mixes the embeddings of the U = 8 UEs of the same run at the same
time step (LayerNorm → 4-head attention → MLP, residual). There are no positions and no UE
ids, so the block is permutation-equivariant over the UEs. Inputs are the relative
measurements up to t only.
- **Batching:** groups of the 8 UEs (one run, one t). The time stretch and the sweep phase
  are shared within a group (one clock, one gNB sweep); offset, noise and dropped sweeps
  stay per UE. For single-UE models the augmented batches are bit-identical to before
  (checked).
- **Selection** runs on whole groups at every 5th time step.

**Leakage tests** (`beam/tests/test_model_multiue.py`, 4/4 pass):
1. Replacing every series of every UE after t by noise leaves the outputs at t
   bit-identical, with and without augmentation. Starting the noise at t itself does change
   them, so the test does detect a boundary error.
2. Groups are independent: data between two groups' times changes only the later group.
3. The attention is live (UE 1's past changes UE 0's output) and permutation-equivariant.
4. `predict()` groups and restores the row order.

**Is there a cross-UE signal?** A simple count on the selection splits: given that another
UE of the same run is observably in a drop at t, how much more likely is a drop onset at
this UE within (t, t+h]? Lift 0.77–0.89 on val and val_shift, 1.12–1.19 on val_gen
(h = 100–300 ms). The crude statistic ignores geometry, so the model may find more, but the
prior is weak.

**Learning check on reduced data** (`--runs 3`: the first 3 runs of every split, so 6
training runs instead of 50; 1 seed; CPU; early stopping as usual):

| model | best epoch / run | val | val_gen | val_shift | selection (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| tcnx | 6 / 15 | 0.099 | 0.023 | 0.030 | 0.0408 | 0.027 |
| tcn | 14 / 23 | 0.195 | 0.010 | 0.060 | 0.0482 | 0.026 |

(onset normalized AP, mean over horizons; val_gen and val_shift on their first 3 runs.)
tcnx learns: train loss falls from 2.0 to 0.54 and val rises to 0.13 during training. On
this little data it is not separable from the TCN with one seed. A full CPU run would take
about 10 h per seed (≈ 15–20 min per epoch at 4 threads), over the 3 h local limit, so the
comparison is a Kaggle run: `SPECS = ['tcnx']`, 3 seeds, against `tcn_gen_geo` (Kaggle
version 4, same rule and data).

### 7.14 Onset-window target (flag, smoke-tested only)

`stage2.py --target window --tol K`. The drop target for horizon h becomes "a drop onset
(label 0 → 1) at some step in (t, t+h]" instead of "in drop at t+h".
- **Tolerance in training only:** a negative whose onset falls within K steps outside the
  window, in (t+h, t+h+K] or (t−K, t], gets loss weight 0. Labels are never flipped. K = 2
  ignores ≈ 0.5 % of the samples.
- **Rates** (one val run): positives are 1.1 / 2.2 / 3.2 % at 100 / 200 / 300 ms. The exact target is 9 %
  (it includes ongoing drops).
- **Tests:** the torch target equals the numpy reference `Split.onset_within` without
  augmentation (`test_window_target_matches_split`).
- **Evaluation and selection:** every model now also reports the window metric (onset
  normalized AP of the window target, not in drop at t: `blockage.window` in the result
  files). Selection still uses the exact-at-t+h onset metric, so both targets are judged by
  the same yardstick.
- **Smoke test:** `--quick`, 2 epochs; tag `tcn_quick_win2_gen_geo`. It trains, and both
  metrics are written. No conclusion at that size. The comparison is a Kaggle run:
  `SPECS = ['tcn --target window --tol 2']`, 3 seeds, against `tcn_gen_geo`.

### 7.15 Absolute + relative inputs, under the corrected rule (Kaggle version 4)

`tcn` and `tcn --absolute`, 3 seeds each, early stopping on the corrected (geometric) rule;
CPU re-inference matches the Kaggle files (max |Δ norm AP| 1e-5). Onset normalized AP, mean
over horizons, mean ± std over seeds (LightGBM: means only in its result file).

| model | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|
| LightGBM-all (ref.) | 0.292 | 0.087 | 0.068 | **0.1202** | 0.094 |
| tcn_abs_gen_geo | 0.299 ± 0.009 | 0.074 ± 0.002 | 0.040 ± 0.004 | **0.0955 ± 0.0025** | 0.041 ± 0.003 |
| tcn_gen_geo | 0.278 ± 0.009 | 0.073 ± 0.004 | 0.039 ± 0.006 | **0.0923 ± 0.0038** | 0.041 ± 0.005 |
| tcn_gen (old stopping rule, §7.2) | 0.325 | 0.072 | 0.027 | 0.0848 ± 0.0074 | 0.043 |

Event recall at thresholds fixed on val for 1 and 5 FA/UE-min, h = 100 / 200 / 300 ms, with
the realized false alarms/UE-min (TCN models: mean over 3 seeds; LightGBM: seed 0 refit).

| split | budget | TCN recall % | FA/min | TCN-abs recall % | FA/min | LGB-all recall % | FA/min |
|---|---|---|---|---|---|---|---|
| val | 1 FA/min | 12 / 12 / 5 | 0.2 / 0.8 / 0.6 | 19 / 16 / 6 | 0.4 / 0.9 / 0.8 | 10 / 12 / 6 | 0.0 / 0.6 / 0.5 |
|  | 5 FA/min | 32 / 30 / 17 | 1.3 / 2.9 / 3.4 | 32 / 32 / 17 | 1.1 / 2.8 / 3.1 | 26 / 27 / 19 | 2.0 / 2.1 / 3.1 |
| val_gen | 1 FA/min | 11 / 10 / 4 | 0.3 / 1.0 / 1.0 | 17 / 13 / 7 | 1.2 / 1.6 / 2.1 | 12 / 12 / 8 | 0.1 / 0.7 / 1.6 |
|  | 5 FA/min | 21 / 17 / 12 | 2.2 / 3.6 / 4.6 | 23 / 20 / 13 | 3.4 / 5.1 / 5.5 | 24 / 19 / 15 | 3.3 / 3.1 / 5.6 |
| val_shift | 1 FA/min | 8 / 8 / 4 | 0.2 / 0.7 / 0.6 | 10 / 9 / 7 | 0.8 / 0.9 / 0.9 | 7 / 7 / 3 | 0.0 / 0.4 / 0.6 |
|  | 5 FA/min | 15 / 13 / 9 | 1.6 / 2.5 / 2.2 | 14 / 14 / 10 | 1.7 / 2.6 / 2.2 | 21 / 13 / 9 | 1.9 / 2.0 / 2.3 |
| test_seen | 1 FA/min | 21 / 21 / 9 | 0.2 / 0.5 / 0.3 | 30 / 25 / 12 | 0.7 / 0.9 / 0.8 | 23 / 21 / 11 | 0.3 / 0.7 / 0.5 |
|  | 5 FA/min | 43 / 38 / 24 | 1.0 / 2.1 / 2.5 | 42 / 39 / 25 | 1.2 / 2.5 / 2.7 | 33 / 35 / 27 | 1.3 / 2.3 / 3.0 |
| test_cars | 1 FA/min | 19 / 21 / 7 | 0.2 / 0.6 / 0.3 | 23 / 21 / 8 | 0.5 / 0.5 / 0.6 | 10 / 11 / 3 | 0.0 / 0.4 / 0.3 |
|  | 5 FA/min | 37 / 38 / 18 | 1.3 / 1.9 / 2.4 | 34 / 38 / 20 | 1.0 / 1.9 / 2.1 | 28 / 29 / 20 | 1.3 / 1.0 / 2.0 |
| test_etoile (dev) | 1 FA/min | 13 / 11 / 4 | 0.1 / 0.8 / 0.4 | 19 / 16 / 7 | 0.2 / 1.3 / 1.2 | 14 / 17 / 4 | 0.0 / 0.1 / 0.2 |
|  | 5 FA/min | 22 / 20 / 11 | 0.7 / 2.9 / 5.2 | 23 / 22 / 16 | 0.6 / 2.9 / 6.1 | 26 / 23 / 17 | 1.1 / 1.4 / 4.1 |

**Findings.**
- **Absolute inputs: +0.003 (0.0955 vs 0.0923), within the seed spread (± 0.006 combined).**
  The gain is on val (0.299 vs 0.278); val_gen and val_shift are unchanged. Absolute inputs
  do not close the gap to LightGBM-all.
- **The rule change helped more than the inputs.** Early stopping on the corrected rule
  raised the TCN from 0.0848 to 0.0923, mostly on munich (val_shift 0.027 → 0.039), at the
  cost of val (0.325 → 0.278).
- **LightGBM-all still leads clearly (0.120),** mainly on munich (0.068 vs 0.040) and etoile
  (0.094 vs 0.041).
- **Event recall:** TCN-abs is higher at the 1 FA/min point but also raises more alarms than
  budgeted on new scenes (val_gen at 100 ms: 17 % recall at 1.2 FA/min, against 11 % at
  0.3 for the TCN). At 5 FA/min the three models are close.

### 7.16 Ensembles of LightGBM-all and the TCNs (no new training)

`beam/model/ensemble.py`, on the cached CPU predictions. For each TCN seed s, members are
combined with the LightGBM-all seed-0 refit, in one of two ways:
- **prob:** weighted mean of the drop probabilities;
- **rank:** weighted mean of each member's rank, i.e. its empirical CDF on val (a fixed,
  deployable transform).

Weights are a grid on the simplex (step 0.1), chosen by the corrected selection score. The
selection-split numbers are therefore in-sample for one or two weights; test_etoile was not
used for the choice. Onset normalized AP, mean over horizons, mean ± std over the 3 TCN
seeds.

| model | weights | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| LightGBM-all (seed-0 refit) | - | 0.292 | 0.087 | 0.073 | **0.1228** | 0.093 |
| tcn_gen_geo | - | 0.278 ± 0.009 | 0.073 ± 0.004 | 0.039 ± 0.006 | **0.0923 ± 0.0038** | 0.041 ± 0.005 |
| tcn_abs_gen_geo | - | 0.299 ± 0.009 | 0.074 ± 0.002 | 0.040 ± 0.004 | **0.0955 ± 0.0025** | 0.041 ± 0.003 |
| lgb_all+tcn_gen_geo (prob) | 0.7/0.3 | 0.331 ± 0.003 | 0.098 ± 0.002 | 0.076 ± 0.006 | **0.1349 ± 0.0023** | 0.092 ± 0.001 |
| lgb_all+tcn_gen_geo (rank) | 0.9/0.1 | 0.313 ± 0.002 | 0.091 ± 0.002 | 0.077 ± 0.008 | **0.1297 ± 0.0042** | 0.100 ± 0.007 |
| lgb_all+tcn_gen_geo+tcn_abs_gen_geo (prob) | 0.6/0.2/0.2 | 0.348 ± 0.002 | 0.103 ± 0.002 | 0.082 ± 0.007 | **0.1431 ± 0.0039** | 0.092 ± 0.003 |
| lgb_all+tcn_gen_geo+tcn_abs_gen_geo (rank) | 0.8/0.1/0.1 | 0.328 ± 0.002 | 0.095 ± 0.003 | 0.074 ± 0.005 | **0.1317 ± 0.0029** | 0.096 ± 0.003 |

**Is the gain real or in-sample?**
- **Weight sensitivity (LGB + TCN, prob):** the corrected score is flat for LGB weights
  0.6–0.8 (0.133–0.135) and above LightGBM alone (0.123) for 0.4–0.9.
- **Leave-one-split-out** (weight chosen on the other two selection splits, scored on the
  held-out one): val 0.331 (LGB 0.292, TCN 0.278), val_gen 0.098 (0.087, 0.073), val_shift
  0.072 (0.073, 0.039). So it gains on val and val_gen and ties LightGBM on munich.

Event recall at thresholds fixed on val, h = 100 / 200 / 300 ms, with the realized false
alarms/UE-min:

| split | budget | LGB-all recall % | FA/min | TCN recall % | FA/min | LGB+TCN recall % | FA/min | LGB+TCN+TCN-abs recall % | FA/min |
|---|---|---|---|---|---|---|---|---|---|
| val | 1 FA/min | 10 / 12 / 6 | 0.0 / 0.6 / 0.5 | 12 / 12 / 5 | 0.2 / 0.8 / 0.6 | 10 / 10 / 5 | 0.0 / 0.5 / 0.5 | 21 / 11 / 4 | 0.6 / 0.4 / 0.5 |
|  | 5 FA/min | 26 / 27 / 19 | 2.0 / 2.1 / 3.1 | 32 / 30 / 17 | 1.3 / 2.9 / 3.4 | 27 / 25 / 17 | 1.3 / 1.7 / 2.8 | 27 / 25 / 17 | 1.1 / 1.7 / 2.5 |
| val_gen | 1 FA/min | 12 / 12 / 8 | 0.1 / 0.7 / 1.6 | 11 / 10 / 4 | 0.3 / 1.0 / 1.0 | 11 / 12 / 6 | 0.1 / 0.5 / 1.2 | 18 / 11 / 6 | 1.6 / 0.4 / 1.2 |
|  | 5 FA/min | 24 / 19 / 15 | 3.3 / 3.1 / 5.6 | 21 / 17 / 12 | 2.2 / 3.6 / 4.6 | 22 / 17 / 13 | 2.8 / 2.3 / 4.6 | 22 / 16 / 13 | 2.4 / 2.1 / 4.2 |
| val_shift | 1 FA/min | 7 / 7 / 3 | 0.0 / 0.4 / 0.6 | 8 / 8 / 4 | 0.2 / 0.7 / 0.6 | 6 / 7 / 3 | 0.0 / 0.3 / 0.5 | 14 / 7 / 3 | 1.0 / 0.3 / 0.5 |
|  | 5 FA/min | 21 / 13 / 9 | 1.9 / 2.0 / 2.3 | 15 / 13 / 9 | 1.6 / 2.5 / 2.2 | 18 / 12 / 9 | 1.8 / 1.4 / 1.5 | 17 / 12 / 10 | 1.4 / 1.2 / 1.3 |
| test_etoile (dev) | 1 FA/min | 14 / 17 / 4 | 0.0 / 0.1 / 0.2 | 13 / 11 / 4 | 0.1 / 0.8 / 0.4 | 11 / 12 / 4 | 0.0 / 0.1 / 0.1 | 22 / 12 / 4 | 0.6 / 0.1 / 0.1 |
|  | 5 FA/min | 26 / 23 / 17 | 1.1 / 1.4 / 4.1 | 22 / 20 / 11 | 0.7 / 2.9 / 5.2 | 25 / 22 / 13 | 1.0 / 1.8 / 3.3 | 25 / 22 / 13 | 0.9 / 1.9 / 3.2 |

**Findings.**
- **Best under the corrected rule: LGB + TCN + TCN-abs, prob, weights 0.6 / 0.2 / 0.2:
  0.1431 ± 0.0039** (LightGBM alone 0.1228; LGB + TCN 0.1349 ± 0.0023). The gain over
  LightGBM is on val (+0.056) and val_gen (+0.016); munich +0.009.
- **On etoile (dev) the probability ensembles are flat** (0.092 vs 0.093). The rank
  ensembles are slightly higher (0.096–0.100), but they were not selected.
- **Event recall does not improve with the AP gain.** At the val-fixed thresholds the
  ensembles warn as many drops as the best single model or fewer (5 FA/min, val:
  27 / 25 / 17 % vs the TCN's 32 / 30 / 17 %), with fewer realized false alarms. The AP
  gain is in the ranking below the strict low-false-alarm end.
- The TCNs add what LightGBM misses on the canyon-like scenes; neither model transfers to
  etoile.

### 7.17 Why LightGBM-all transfers better than the TCN

`beam/model/lgb_explain.py`. LightGBM-all is refit per horizon (stage-1 parameters, seed 0,
train + train_gen); its onset normalized AP is val 0.292, val_gen
0.087, val_shift 0.073 (test_etoile dev
0.093). The 62 features fall into six groups:
- **gain share:** split gain in training;
- **permutation drop:** loss of onset normalized AP when the group's columns are permuted
  jointly (mean over horizons and 3 permutations; % of the split's AP);
- **SHAP share:** mean |contribution| (LightGBM `pred_contrib`) on munich onset samples.

| group (n features) | gain share (training) | perm. drop val | val_gen | val_shift | test_etoile (dev) | SHAP share (val_shift) | the TCN sees it? |
|---|---|---|---|---|---|---|---|
| abs_level (20) | 15 % | 0.251 (86 %) | 0.056 (64 %) | 0.060 (82 %) | 0.059 (63 %) | 39 % | no (relative inputs); --absolute: yes, but shifted by the +-6 dB offset augmentation |
| serving_dyn (16) | 6 % | 0.212 (72 %) | 0.039 (45 %) | 0.060 (82 %) | 0.065 (70 %) | 13 % | yes (serving deltas over the 1 s window) |
| sweep_rel (12) | 6 % | 0.186 (64 %) | 0.050 (58 %) | 0.047 (64 %) | 0.026 (28 %) | 18 % | yes (relative sweep map, detection mask) |
| beam_id (3) | 3 % | 0.144 (49 %) | 0.037 (43 %) | 0.035 (48 %) | 0.058 (62 %) | 16 % | yes (serving-beam one-hot) |
| beam_hist (3) | 1 % | 0.058 (20 %) | 0.013 (15 %) | 0.012 (17 %) | 0.004 (5 %) | 2 % | yes (tss, new-sweep flag, one-hot history) |
| drop_state (8) | 68 % | 0.009 (3 %) | 0.002 (3 %) | 0.008 (11 %) | 0.003 (3 %) | 12 % | yes (obs_drop, obs_gap scalars) |

**Findings.**
- **The absolute level drives the onset predictions on every scene.** It is the serving
  SNR and its 5–100-step mean/min/max, plus the top / mean / min sweep levels. Permuting it
  removes 86 % of the AP on val, 64 % on val_gen and 82 % on munich, and it holds the
  largest SHAP share (39 %). Serving dynamics matter as much on munich (82 %), but the TCN
  sees those, so the gap lies in the absolute levels and how they combine with the
  dynamics: permuting one group also breaks its interactions with the others.
- **The observable drop state dominates training gain but not onsets.** It holds 68 % of
  the gain (obs_drop_now alone 51 %), yet permuting it costs only 3–11 % of the onset AP:
  it separates ongoing drops, not new ones.
- **The TCN sees every group except the absolute level.** Its inputs are relative by
  design; with `--absolute` it gets the absolute sweep and serving levels, but shifted by
  the ±6 dB random offset augmentation. A ±6 dB jitter is wider than the level differences
  that matter, so it removes most of the absolute information. This fits §7.15: TCN-abs
  gains on val only, not on munich.
- **The importance profile is the same on munich as on val.** Munich is not a different
  mechanism; it is the same mechanism read through absolute levels, which the TCN cannot
  see.
- **Proposed hybrid:** give the TCN the stage-1 features as extra per-step inputs, computed
  from the un-augmented reported measurements (as LightGBM sees them) and standardized
  with training statistics. `--hand abs` adds the 23 absolute features (20 levels + 3 beam
  ids); `--hand all` adds all 62.
- **Cheaper ablation of the same idea:** `tcn --absolute --aug-off offset`, which keeps the
  absolute inputs but drops the offset augmentation.

**Hybrid learning check** (`--runs 3`: the first 3 runs per split, 6 training runs, 1 seed,
CPU, normal early stopping; tests: the hand features at t do not depend on anything after
t, and they are appended unchanged to the TCN inputs):

| model | best epoch / run | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| tcn | 14 / 23 | 0.195 | 0.010 | 0.060 | 0.0482 | 0.026 |
| tcn --hand abs | 25 / 34 | 0.214 | 0.016 | 0.052 | 0.0565 | 0.025 |

On this little data the hybrid learns and scores higher (+0.008, 1 seed: not conclusive;
munich slightly lower). The full comparison is a Kaggle run.

### 7.18 Kaggle version 5: multi-UE model and onset-window target

`tcnx` and `tcn --target window --tol 2`, 3 seeds each, corrected rule. CPU re-inference
matches the Kaggle files (max |Δ norm AP| 2.8e-5 for tcnx, 1.1e-6 for the window model).
Onset normalized AP of the exact target (in drop at t+h, not in drop at t), mean over
horizons; the window metric is the onset-window target (§7.14), for the exact models from
their cached predictions.

| model | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) | window metric val / val_gen / val_shift |
|---|---|---|---|---|---|---|
| LightGBM-all (ref.) | 0.292 | 0.087 | 0.068 | **0.1202** | 0.094 | - |
| tcn_win2_gen_geo | 0.310 ± 0.024 | 0.086 ± 0.009 | 0.057 ± 0.004 | **0.1147 ± 0.0040** | 0.040 ± 0.010 | 0.328 / 0.106 / 0.055 |
| tcn_abs_gen_geo | 0.299 ± 0.009 | 0.074 ± 0.002 | 0.040 ± 0.004 | **0.0955 ± 0.0025** | 0.041 ± 0.003 | 0.291 / 0.093 / 0.042 |
| tcn_gen_geo | 0.278 ± 0.009 | 0.073 ± 0.004 | 0.039 ± 0.006 | **0.0923 ± 0.0038** | 0.041 ± 0.005 | 0.279 / 0.094 / 0.043 |
| tcnx_gen_geo | 0.209 ± 0.004 | 0.061 ± 0.003 | 0.025 ± 0.003 | **0.0679 ± 0.0030** | 0.036 ± 0.001 | 0.217 / 0.078 / 0.031 |

Event recall at val-fixed thresholds, **exact event metric** (warning h to h + 200 ms
before the onset; §7.3), h = 100 / 200 / 300 ms, with the realized false alarms/UE-min:

| split | budget | TCN recall % | FA/min | TCN-window recall % | FA/min | TCNX recall % | FA/min | LGB-all recall % | FA/min |
|---|---|---|---|---|---|---|---|---|---|
| val | 1 | 12 / 12 / 5 | 0.2 / 0.8 / 0.6 | 23 / 15 / 10 | 0.8 / 0.8 / 0.8 | 13 / 9 / 5 | 0.2 / 0.5 / 0.8 | 10 / 12 / 6 | 0.0 / 0.6 / 0.5 |
|  | 5 | 32 / 30 / 17 | 1.3 / 2.9 / 3.4 | 41 / 30 / 21 | 4.0 / 4.2 / 3.5 | 28 / 27 / 18 | 1.8 / 3.5 / 3.8 | 26 / 27 / 19 | 2.0 / 2.1 / 3.1 |
| val_gen | 1 | 11 / 10 / 4 | 0.3 / 1.0 / 1.0 | 12 / 7 / 6 | 3.3 / 3.4 / 3.7 | 12 / 8 / 5 | 0.4 / 0.7 / 1.1 | 12 / 12 / 8 | 0.1 / 0.7 / 1.6 |
|  | 5 | 21 / 17 / 12 | 2.2 / 3.6 / 4.6 | 27 / 17 / 12 | 11.6 / 11.7 / 9.6 | 23 / 20 / 13 | 3.7 / 6.0 / 5.4 | 24 / 19 / 15 | 3.3 / 3.1 / 5.6 |
| val_shift | 1 | 8 / 8 / 4 | 0.2 / 0.7 / 0.6 | 6 / 5 / 3 | 0.9 / 1.0 / 1.0 | 8 / 7 / 5 | 0.2 / 0.4 / 0.5 | 7 / 7 / 3 | 0.0 / 0.4 / 0.6 |
|  | 5 | 15 / 13 / 9 | 1.6 / 2.5 / 2.2 | 16 / 11 / 7 | 4.3 / 4.0 / 3.3 | 15 / 14 / 11 | 1.7 / 2.9 / 2.3 | 21 / 13 / 9 | 1.9 / 2.0 / 2.3 |
| test_seen | 1 | 21 / 21 / 9 | 0.2 / 0.5 / 0.3 | 23 / 14 / 8 | 0.7 / 0.6 / 0.6 | 23 / 19 / 14 | 0.4 / 0.6 / 0.8 | 23 / 21 / 11 | 0.3 / 0.7 / 0.5 |
|  | 5 | 43 / 38 / 24 | 1.0 / 2.1 / 2.5 | 46 / 31 / 19 | 3.0 / 3.5 / 3.0 | 36 / 36 / 26 | 1.9 / 3.2 / 3.0 | 33 / 35 / 27 | 1.3 / 2.3 / 3.0 |
| test_cars | 1 | 19 / 21 / 7 | 0.2 / 0.6 / 0.3 | 18 / 16 / 10 | 1.1 / 1.0 / 1.1 | 13 / 13 / 7 | 0.1 / 0.2 / 0.5 | 10 / 11 / 3 | 0.0 / 0.4 / 0.3 |
|  | 5 | 37 / 38 / 18 | 1.3 / 1.9 / 2.4 | 38 / 33 / 20 | 3.6 / 3.5 / 2.9 | 26 / 30 / 18 | 1.3 / 1.9 / 2.2 | 28 / 29 / 20 | 1.3 / 1.0 / 2.0 |
| test_etoile (dev) | 1 | 13 / 11 / 4 | 0.1 / 0.8 / 0.4 | 2 / 2 / 1 | 1.3 / 1.4 / 1.3 | 14 / 8 / 4 | 0.0 / 0.3 / 0.4 | 14 / 17 / 4 | 0.0 / 0.1 / 0.2 |
|  | 5 | 22 / 20 / 11 | 0.7 / 2.9 / 5.2 | 10 / 7 / 5 | 5.5 / 5.8 / 4.2 | 22 / 22 / 15 | 1.0 / 4.7 / 4.8 | 26 / 23 / 17 | 1.1 / 1.4 / 4.1 |

The same with the **window event metric** (`metrics.event_metrics(mode="window")`: warned
if an alarm falls in the h steps before the onset; false alarm = an alarm, not in drop at t,
with no onset within h + 200 ms; thresholds fixed on val in the same mode). A perfect
window predictor scores recall 1.0 in both modes (checked), so the exact metric does not by
itself penalize the window target.

| split | budget | TCN recall % | FA/min | TCN-window recall % | FA/min | TCNX recall % | FA/min | LGB-all recall % | FA/min |
|---|---|---|---|---|---|---|---|---|---|
| val | 1 | 13 / 23 / 30 | 0.7 / 0.7 / 0.6 | 30 / 33 / 34 | 0.8 / 0.8 / 0.7 | 11 / 16 / 24 | 0.6 / 0.6 / 0.8 | 9 / 20 / 34 | 0.4 / 0.6 / 0.6 |
|  | 5 | 36 / 43 / 48 | 2.6 / 2.6 / 2.9 | 44 / 51 / 53 | 3.3 / 4.1 / 4.7 | 29 / 42 / 49 | 3.1 / 3.2 / 3.9 | 36 / 44 / 49 | 3.1 / 1.9 / 2.2 |
| val_gen | 1 | 8 / 12 / 15 | 0.7 / 0.8 / 0.7 | 17 / 20 / 21 | 3.3 / 3.3 / 3.3 | 9 / 10 / 16 | 0.8 / 0.6 / 1.0 | 9 / 14 / 24 | 0.4 / 0.5 / 0.9 |
|  | 5 | 19 / 25 / 32 | 3.6 / 3.0 / 3.4 | 32 / 38 / 44 | 9.8 / 11.1 / 11.8 | 22 / 28 / 36 | 5.3 / 5.3 / 5.9 | 27 / 30 / 36 | 4.4 / 2.5 / 3.0 |
| val_shift | 1 | 9 / 13 / 16 | 0.4 / 0.6 / 0.7 | 5 / 8 / 8 | 0.9 / 1.0 / 0.9 | 8 / 8 / 12 | 0.4 / 0.3 / 0.5 | 6 / 14 / 22 | 0.1 / 0.2 / 0.6 |
|  | 5 | 20 / 22 / 24 | 2.0 / 2.2 / 2.8 | 16 / 20 / 22 | 3.2 / 3.9 / 4.1 | 21 / 22 / 28 | 2.2 / 2.7 / 3.2 | 28 / 28 / 35 | 2.3 / 1.7 / 1.9 |
| test_seen | 1 | 12 / 24 / 34 | 0.5 / 0.5 / 0.6 | 30 / 34 / 37 | 0.7 / 0.6 / 0.6 | 10 / 16 / 30 | 0.8 / 0.7 / 0.9 | 9 / 27 / 40 | 0.3 / 0.6 / 0.7 |
|  | 5 | 39 / 51 / 62 | 2.0 / 1.9 / 2.5 | 53 / 60 / 64 | 2.7 / 3.4 / 4.1 | 29 / 42 / 56 | 2.9 / 3.0 / 3.9 | 33 / 48 / 56 | 2.1 / 2.2 / 1.6 |
| test_cars | 1 | 13 / 26 / 34 | 0.5 / 0.6 / 0.7 | 25 / 28 / 29 | 1.1 / 1.0 / 1.0 | 5 / 15 / 22 | 0.3 / 0.3 / 0.7 | 3 / 21 / 30 | 0.1 / 0.4 / 0.4 |
|  | 5 | 33 / 43 / 53 | 2.1 / 1.8 / 2.1 | 41 / 47 / 52 | 3.0 / 3.3 / 3.8 | 21 / 35 / 46 | 2.0 / 1.8 / 2.0 | 31 / 41 / 45 | 1.8 / 1.0 / 1.7 |
| test_etoile (dev) | 1 | 9 / 10 / 11 | 1.1 / 0.8 / 0.8 | 2 / 3 / 3 | 1.3 / 1.4 / 1.3 | 9 / 9 / 12 | 1.0 / 0.3 / 0.3 | 9 / 16 / 20 | 0.1 / 0.0 / 0.3 |
|  | 5 | 17 / 21 / 24 | 3.8 / 2.8 / 2.5 | 9 / 13 / 15 | 4.4 / 5.7 / 6.3 | 19 / 24 / 28 | 4.2 / 4.6 / 4.6 | 24 / 30 / 32 | 3.6 / 1.3 / 1.9 |

**Findings.**
- **The onset-window target is the best single model under the corrected rule: 0.1147 ±
  0.0040 vs 0.0923 ± 0.0038** for the same TCN with the exact target, judged on the exact
  metric (gap beyond the seed spread). The gain is largest on munich (0.057 vs 0.039) and
  val_gen (0.086 vs 0.073). It is also better on its own window metric (0.328 / 0.106 /
  0.055 vs 0.279 / 0.094 / 0.043). It is close to LightGBM-all (0.120), but etoile (dev)
  is unchanged (0.040).
- **At a fixed false-alarm budget the gain holds only on canyon-like scenes.** With
  thresholds fixed on val, the window model has the highest recall on val in both event
  metrics. On test_seen and test_cars it is highest in the window metric; in the exact
  metric it is mixed at 200–300 ms. Its threshold transfers badly to new scenes: val_gen
  gets 3.3 FA/min at the 1 FA budget and 9.6–11.8 at the 5 budget; munich and etoile get
  lower recall than the TCN or LightGBM. A per-scene threshold (calibration) is needed before its
  AP gain becomes a deployable gain.
- **The multi-UE model is worse: 0.0679 ± 0.0030,** lower on every split (val 0.209,
  munich 0.025). Mixing the 8 UEs of a run did not help. Consistent with the weak cross-UE
  lift of §7.13, the attention adds noise rather than a usable signal at this data size. I
  do not pursue it further without a geometry-aware design (positions are excluded by
  design here).

### 7.19 Ensembles with the onset-window TCN

As §7.16 (`ensemble.py --nets tcn_win2_gen_geo tcn_gen_geo --name win`).

| model | weights | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| LightGBM-all (seed-0 refit) | - | 0.292 | 0.087 | 0.073 | **0.1228** | 0.093 |
| tcn_win2_gen_geo | - | 0.310 ± 0.024 | 0.086 ± 0.009 | 0.057 ± 0.004 | **0.1147 ± 0.0040** | 0.040 ± 0.010 |
| tcn_gen_geo | - | 0.278 ± 0.009 | 0.073 ± 0.004 | 0.039 ± 0.006 | **0.0923 ± 0.0038** | 0.041 ± 0.005 |
| lgb_all+tcn_win2_gen_geo (prob) | 0.6/0.4 | 0.372 ± 0.013 | 0.115 ± 0.007 | 0.096 ± 0.003 | **0.1602 ± 0.0038** | 0.092 ± 0.007 |
| lgb_all+tcn_win2_gen_geo (rank) | 0.7/0.3 | 0.386 ± 0.006 | 0.111 ± 0.005 | 0.101 ± 0.008 | **0.1627 ± 0.0049** | 0.105 ± 0.009 |
| lgb_all+tcn_win2_gen_geo+tcn_gen_geo (prob) | 0.5/0.4/0.1 | 0.376 ± 0.014 | 0.117 ± 0.006 | 0.095 ± 0.002 | **0.1609 ± 0.0037** | 0.089 ± 0.009 |
| lgb_all+tcn_win2_gen_geo+tcn_gen_geo (rank) | 0.6/0.3/0.1 | 0.386 ± 0.006 | 0.114 ± 0.003 | 0.097 ± 0.009 | **0.1623 ± 0.0047** | 0.100 ± 0.008 |

- **Robustness (LGB + TCN-window, rank):** the corrected score is flat for LGB weights
  0.5–0.8 (0.160–0.163). Leave-one-split-out (weight chosen on the other two splits)
  beats both members on every held-out split: val 0.386 (LGB 0.292, TCN-window 0.310),
  val_gen 0.111 (0.087, 0.086), munich 0.101 (0.073, 0.057).
- **Best so far under the corrected rule: LightGBM-all + TCN-window, rank average 0.7 /
  0.3: 0.1627 ± 0.0049** (LightGBM alone 0.1228). etoile (dev) 0.105 vs 0.093; it was not
  used for the choice.
- **Event recall at val-fixed thresholds (exact metric):** higher than LightGBM on val
  (5 FA/min: 38 / 39 / 29 % vs 26 / 27 / 19 %). Like its window member, it overshoots the
  false-alarm budget on val_gen (7–10 FA/min at the 5 budget). Threshold calibration per
  scene is the next blocker.

### 7.20 Next steps (after §7.15–7.19)

Best so far under the corrected rule: **LightGBM-all + TCN-window, rank 0.7 / 0.3, 0.1627 ±
0.0049**; best single network: **TCN-window, 0.1147 ± 0.0040**.

1. **Kaggle (GPU):** test the hybrid with and without the window target, plus the cheaper
   test of the offset hypothesis (§7.17). Each spec has its own baseline: hybrid vs
   `tcn_gen_geo`; hybrid + window vs `tcn_win2_gen_geo`; absolute without offset + window
   vs `tcn_win2_gen_geo`.
   `SPECS = ['tcn --hand abs --target window --tol 2', 'tcn --hand abs',
   'tcn --absolute --aug-off offset --target window --tol 2']`, 3 seeds, no LightGBM.
2. **Per-scene threshold calibration:** the AP gains (window target, ensembles) do not
   survive val-fixed thresholds on new scenes (val_gen false alarms 2–3× the budget). The
   conformal step (`conformal.py`) should calibrate per scene or adapt online, not only on
   val.
3. **Multi-UE:** dropped in its current form (§7.18).
4. **Reduced sweep:** a "best beam now" head trained with random sweep periods (§7.12).

### 7.21 Per-site threshold calibration (best ensemble)

`beam/model/calibrate.py`. Score: LightGBM-all + TCN-window, rank 0.7 / 0.3 (§7.19), per
TCN seed. A site calibrates its own alarm threshold on the **first m seconds of one of its
runs**, using only the drops it has **observed** there: the observable drop state from the
reported serving SNR, never the ground truth. The threshold is the lowest one whose observed
false alarms per UE-minute stay within the budget.
- **Evaluation:** ground truth, on the site's other runs. val_gen: 5 scenes × 2 runs, 1
  calibrates and the other tests. munich: 1 run calibrates and the other 5 test. Every run
  takes a turn; means over rotations and 3 seeds. Exact event metric.
- **Bias correction:** observed labels undercount drops, so the observed false-alarm rate
  is too low. Measured on val at the val threshold: true FA 0.63 vs observed-label FA 0.41 per UE-min at the val threshold;
  true FA 3.78 vs observed-label FA 3.17 per UE-min at the val threshold. The ratio true / observed rescales the site's target (budget /
  ratio).
- **Oracle:** the threshold chosen on the test runs' own ground truth, the best any single
  threshold can do.
- One run is 60 s × 8 UEs, so 60 s of calibration = 8 UE-minutes.

**val_gen, 1 FA/UE-min** (recall % and realized FA, h = 100 / 200 / 300 ms; last column: %
of (site, run, seed, horizon) cells within budget)

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 13 / 7 / 5 | 1.8 / 0.8 / 1.4 | 37 % |
| site, first 20 s of 1 run | 14 / 9 / 4 | 1.9 / 1.3 / 0.9 | 49 % |
| site, first 60 s of 1 run | 11 / 8 / 4 | 1.1 / 1.2 / 0.8 | 51 % |
| site + val bias correction, 20 s | 11 / 8 / 4 | 1.3 / 1.1 / 0.9 | 59 % |
| site + val bias correction, 60 s | 9 / 7 / 4 | 0.8 / 0.8 / 0.9 | 64 % |
| oracle (test labels) | 8 / 7 / 4 | 0.5 / 0.6 / 0.7 | 100 % |

**val_gen, 5 FA/UE-min**

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 31 / 21 / 13 | 10.0 / 8.1 / 7.0 | 18 % |
| site, first 20 s of 1 run | 24 / 17 / 10 | 6.4 / 5.0 / 4.3 | 59 % |
| site, first 60 s of 1 run | 24 / 17 / 10 | 5.8 / 4.9 / 4.2 | 51 % |
| site + val bias correction, 20 s | 21 / 16 / 10 | 4.7 / 4.2 / 4.2 | 69 % |
| site + val bias correction, 60 s | 21 / 15 / 10 | 4.4 / 4.0 / 4.0 | 72 % |
| oracle (test labels) | 20 / 16 / 11 | 3.9 / 4.0 / 4.3 | 100 % |

**munich, 1 FA/UE-min**

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 10 / 4 / 3 | 0.7 / 0.4 / 0.8 | 93 % |
| site, first 20 s of 1 run | 17 / 10 / 4 | 2.0 / 2.1 / 0.9 | 37 % |
| site, first 60 s of 1 run | 18 / 9 / 4 | 1.9 / 1.7 / 0.9 | 31 % |
| site + val bias correction, 20 s | 14 / 9 / 4 | 1.5 / 1.6 / 0.9 | 43 % |
| site + val bias correction, 60 s | 13 / 6 / 4 | 1.1 / 0.8 / 1.0 | 57 % |
| oracle (test labels) | 10 / 7 / 3 | 0.8 / 0.7 / 0.8 | 100 % |

**munich, 5 FA/UE-min**

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 23 / 12 / 7 | 3.1 / 2.7 / 2.6 | 100 % |
| site, first 20 s of 1 run | 32 / 22 / 13 | 7.1 / 6.3 / 4.8 | 44 % |
| site, first 60 s of 1 run | 30 / 22 / 13 | 5.7 / 5.8 / 4.5 | 44 % |
| site + val bias correction, 20 s | 29 / 19 / 13 | 5.6 / 5.0 / 4.8 | 61 % |
| site + val bias correction, 60 s | 28 / 18 / 12 | 4.7 / 4.4 / 4.5 | 70 % |
| oracle (test labels) | 27 / 18 / 13 | 4.3 / 4.4 / 4.3 | 100 % |

**How much local data?** munich with 1, 2 or 3 whole calibration runs (bias-corrected),
tested on the same 3 other runs:

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 23 / 12 / 8 | 3.1 / 2.7 / 2.6 | 100 % |
| site + val bias correction, 60 s | 27 / 18 / 12 | 4.7 / 4.4 / 4.5 | 74 % |
| site + val bias correction, 120 s | 27 / 19 / 13 | 4.7 / 4.6 / 4.7 | 59 % |
| site + val bias correction, 180 s | 27 / 19 / 12 | 4.6 / 4.5 / 4.4 | 70 % |
| oracle (test labels) | 27 / 18 / 12 | 4.2 / 4.3 / 4.2 | 100 % |

**Findings.**
- **The val-fixed threshold fails on generated scenes and is too cautious on munich.**
  val_gen at the 5 budget realizes 10.0 / 8.1 / 7.0 FA/UE-min (18 % of cells within
  budget); munich realizes 2.6–3.1 and leaves recall unused (23 / 12 / 7 % vs the oracle's
  27 / 18 / 13 %).
- **Plain site calibration overshoots.** It halves the val_gen overshoot but stays above
  budget, and on munich it makes things worse (4.5–7.1 FA/UE-min). The cause is the
  observed-label bias, not too little data.
- **Site calibration with the val bias correction reaches oracle-level recall at about the
  budget on both site types.** With 60 s of one run, val_gen at the 5 budget gets
  21 / 15 / 10 % at 4.4 / 4.0 / 4.0 FA (oracle 20 / 16 / 11 % at 3.9–4.3); munich gets
  28 / 18 / 12 % at 4.7 / 4.4 / 4.5 (oracle 27 / 18 / 13 %).
- **Individual cells still miss the budget 26–43 % of the time.** The residual is
  run-to-run variation of the test runs, so more calibration data does not fix it.
- **Minutes needed: about 1 minute of one run (8 UE-minutes).** 20 s is noticeably worse
  (val_gen at the 5 budget: 4.7 / 4.2 / 4.2 FA, 69 % within). 2–3 minutes add nothing on
  munich.
- **For deployment:** calibrate per site after about 1 min, with the bias ratio from val,
  and keep a safety margin (e.g. target 0.8 × budget) if the budget must hold per run.
  Online re-calibration as drops accumulate is the natural next step.

### 7.22 Random Forest baseline (same 62 features as LightGBM)

`beam/model/rf_reference.py`. Same features and training splits (train + train_gen), one
forest per horizon. 200 trees with 50 % bootstrap samples per tree (CPU budget, 2 threads).
(min_samples_leaf, max_features) was chosen on seed 0 from {5, 20, 50} × {sqrt, 0.33} by
the corrected score:

| setting | val | val_gen | val_shift | corrected (geometric) |
|---|---|---|---|---|
| (5, 0.33) | 0.275 | 0.071 | 0.051 | **0.1001** |
| (5, sqrt) | 0.240 | 0.065 | 0.048 | 0.0914 |
| (20, 0.33) | 0.215 | 0.069 | 0.045 | 0.0875 |
| (50, 0.33) | 0.166 | 0.065 | 0.037 | 0.0733 |
| (20, sqrt) | 0.161 | 0.060 | 0.037 | 0.0707 |
| (50, sqrt) | 0.112 | 0.054 | 0.031 | 0.0575 |

Chosen (5, 0.33), 3 seeds: **0.1004 ± 0.0004** (val 0.275, val_gen 0.071, val_shift 0.051;
test_etoile dev 0.077 ± 0.002).

Event recall at val-fixed thresholds, h = 100 / 200 / 300 ms (realized FA/UE-min):

| split | 1 FA/min | FA/min | 5 FA/min | FA/min |
|---|---|---|---|---|
| val | 9 / 10 / 3 | 0.1 / 0.4 / 0.6 | 22 / 25 / 15 | 2.0 / 2.8 / 2.9 |
| val_gen | 11 / 12 / 4 | 0.0 / 0.5 / 0.8 | 22 / 19 / 15 | 3.1 / 3.7 / 5.1 |
| val_shift | 7 / 9 / 2 | 0.0 / 0.3 / 0.3 | 20 / 15 / 11 | 2.4 / 2.6 / 2.1 |
| test_etoile (dev) | 14 / 16 / 1 | 0.0 / 0.1 / 0.1 | 25 / 24 / 15 | 1.1 / 3.3 / 3.2 |

**Findings.**
- **On the same features the Random Forest is below LightGBM-all (0.100 vs 0.120)** but
  above the plain TCN (0.092) and the TCN-abs (0.096). The gap to LightGBM is on val
  (0.275 vs 0.292), val_gen (0.071 vs 0.087) and munich (0.051 vs 0.068). Boosting, not
  the feature set alone, gives LightGBM its edge.
- **The best setting is at the edge of the grid** (smallest leaves, larger feature
  fraction), so a finer search might add a little; it is unlikely to close a 0.02 gap.
- **Its val-fixed thresholds hold the budget better than LightGBM's on val_gen** (3.1–5.1
  FA/UE-min at the 5 budget), at similar recall.

### 7.23 Deployability audit, Kaggle version 6 (hybrids) and the new ensembles

**Are the rank ensembles causal?** Yes. `ensemble.val_cdf` maps each member's score through
the empirical CDF of that member's **val** scores (per seed and horizon). It is a fixed
lookup table built from unlabeled val scores and applied unchanged to every split; nothing
of the evaluated split enters it. Only on val itself is the table fit on the scores it
ranks, so it was rebuilt from other splits (LightGBM-all + TCN-window, rank 0.7 / 0.3):

| CDF table from | corrected | val | val_gen | val_shift | test_etoile (dev) |
|---|---|---|---|---|---|
| val (used) | 0.1627 ± 0.0049 | 0.386 | 0.111 | 0.101 | 0.105 |
| val_gen | 0.1624 ± 0.0050 | 0.388 | 0.111 | 0.100 | 0.105 |
| val_shift | 0.1599 ± 0.0049 | 0.385 | 0.109 | 0.098 | 0.104 |
| none (probability average 0.6 / 0.4) | 0.1602 ± 0.0038 | 0.372 | 0.115 | 0.096 | 0.092 |

0.1627 holds. The recall and per-site calibration results (§7.19, §7.21) used the same
val table.

**Kaggle version 6** (3 seeds each; CPU re-inference of the hybrid matches Kaggle, max
|Δ norm AP| 1.2e-5, which also checks the hand-feature path outside training):

| model | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|
| LightGBM-all (ref.) | 0.292 | 0.087 | 0.068 | **0.1202** | 0.094 |
| `tcn --hand abs --target window --tol 2` | 0.320 ± 0.012 | 0.114 ± 0.006 | 0.083 ± 0.019 | **0.1438 ± 0.0066** | 0.052 ± 0.010 |
| `tcn --absolute --aug-off offset --target window --tol 2` | 0.351 ± 0.037 | 0.094 ± 0.008 | 0.056 ± 0.005 | **0.1225 ± 0.0062** | 0.057 ± 0.016 |
| `tcn --target window --tol 2 (§7.18)` | 0.310 ± 0.024 | 0.086 ± 0.009 | 0.057 ± 0.004 | **0.1147 ± 0.0040** | 0.040 ± 0.010 |
| `tcn --hand abs` | 0.290 ± 0.018 | 0.088 ± 0.008 | 0.045 ± 0.011 | **0.1035 ± 0.0094** | 0.041 ± 0.002 |
| `tcn (§7.15)` | 0.278 ± 0.009 | 0.073 ± 0.004 | 0.039 ± 0.006 | **0.0923 ± 0.0038** | 0.041 ± 0.005 |

- **The hybrid with the window target is the best single model: 0.1438 ± 0.0066**, above
  LightGBM-all (0.1202) by more than the seed spread. Munich 0.083 vs 0.068; etoile (dev)
  0.052.
- **The hand-crafted features and the window target stack.** Each alone gives about
  +0.01–0.02 (hybrid +0.011, window +0.022); together +0.052 over the TCN.
- **Without the offset augmentation, absolute inputs help the window TCN a little** (0.1225
  vs 0.1147, within the seed spread). That fits the offset hypothesis of §7.17, but the
  hand features are clearly better.

**Ensembles with the hybrid** (`ensemble.py --nets tcn_win2_handabs_gen_geo tcn_win2_gen_geo
--name hand`):

| model | weights | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| LightGBM-all (seed-0 refit) | - | 0.292 | 0.087 | 0.073 | **0.1228** | 0.093 |
| tcn_win2_handabs_gen_geo | - | 0.320 ± 0.012 | 0.114 ± 0.006 | 0.083 ± 0.019 | **0.1438 ± 0.0066** | 0.052 ± 0.010 |
| tcn_win2_gen_geo | - | 0.310 ± 0.024 | 0.086 ± 0.009 | 0.057 ± 0.004 | **0.1147 ± 0.0040** | 0.040 ± 0.010 |
| lgb_all+tcn_win2_handabs_gen_geo (prob) | 0.5/0.5 | 0.381 ± 0.006 | 0.139 ± 0.004 | 0.116 ± 0.011 | **0.1827 ± 0.0037** | 0.088 ± 0.013 |
| lgb_all+tcn_win2_handabs_gen_geo (rank) | 0.5/0.5 | 0.397 ± 0.005 | 0.131 ± 0.005 | 0.111 ± 0.006 | **0.1795 ± 0.0061** | 0.096 ± 0.010 |
| lgb_all+tcn_win2_handabs_gen_geo+tcn_win2_gen_geo (prob) | 0.4/0.4/0.2 | 0.388 ± 0.008 | 0.143 ± 0.002 | 0.119 ± 0.008 | **0.1875 ± 0.0047** | 0.088 ± 0.013 |
| lgb_all+tcn_win2_handabs_gen_geo+tcn_win2_gen_geo (rank) | 0.5/0.4/0.1 | 0.402 ± 0.007 | 0.131 ± 0.004 | 0.115 ± 0.005 | **0.1823 ± 0.0053** | 0.098 ± 0.011 |

- **Best two-member ensemble: LightGBM-all + hybrid-window, plain probability average 0.5 /
  0.5: 0.1827 ± 0.0037.** It needs no lookup table at all. 0.5 is the peak of the weight
  curve (0.1790 at 0.4 and 0.6). Leave-one-split-out picks 0.5 every time and beats both
  members on every held-out split: val 0.381 (LGB 0.292, hybrid 0.320), val_gen 0.139
  (0.087, 0.114), munich 0.116 (0.073, 0.083).
- The three-member version (+ TCN-window, 0.4 / 0.4 / 0.2) scores 0.1875 ± 0.0047: +0.005,
  within the spread, for twice the network cost. Not kept.

Event recall at val-fixed thresholds (exact metric; recall %, h = 100 / 200 / 300 ms, with
the realized FA/UE-min):

| split | budget | LGB-all | hybrid-window | LGB + hybrid-window |
|---|---|---|---|---|
| val | 1 | 10 / 12 / 6 (0.0 / 0.6 / 0.5) | 28 / 16 / 10 (0.8 / 0.8 / 0.9) | 34 / 24 / 13 (0.9 / 0.8 / 0.8) |
|  | 5 | 26 / 27 / 19 (2.0 / 2.1 / 3.1) | 45 / 31 / 22 (4.1 / 4.1 / 4.4) | 34 / 35 / 28 (0.9 / 2.0 / 3.5) |
| val_gen | 1 | 12 / 12 / 8 (0.1 / 0.7 / 1.6) | 13 / 9 / 6 (3.5 / 3.7 / 3.8) | 24 / 15 / 8 (2.2 / 2.0 / 2.4) |
|  | 5 | 24 / 19 / 15 (3.3 / 3.1 / 5.6) | 34 / 21 / 16 (14.2 / 12.4 / 11.5) | 24 / 23 / 17 (2.2 / 5.0 / 8.0) |
| val_shift | 1 | 7 / 7 / 3 (0.0 / 0.4 / 0.6) | 9 / 7 / 3 (1.4 / 1.6 / 1.7) | 19 / 11 / 5 (1.3 / 0.8 / 0.8) |
|  | 5 | 21 / 13 / 9 (1.9 / 2.0 / 2.3) | 22 / 14 / 11 (6.5 / 5.4 / 5.0) | 19 / 17 / 13 (1.3 / 2.3 / 3.0) |
| test_etoile (dev) | 1 | 14 / 17 / 4 (0.0 / 0.1 / 0.2) | 5 / 4 / 4 (1.4 / 2.6 / 2.9) | 25 / 13 / 6 (0.5 / 0.6 / 1.4) |
|  | 5 | 26 / 23 / 17 (1.1 / 1.4 / 4.1) | 18 / 15 / 14 (11.0 / 10.5 / 11.1) | 25 / 24 / 18 (0.5 / 2.2 / 5.0) |

- **The ensemble holds its val-fixed false-alarm budget much better than the hybrid alone**
  (val_gen at the 5 budget: 2.2 / 5.0 / 8.0 vs 14.2 / 12.4 / 11.5). At the 1 FA budget it
  has the best 100 ms recall on every split (munich 19 % vs 7–9 %).

**Per-site calibration of LightGBM-all + hybrid-window** (§7.21 method, 60 s of one run,
val bias correction):

val_gen, 1 FA/UE-min

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 24 / 15 / 8 | 2.2 / 2.0 / 2.4 | 9 % |
| site + val bias correction, 60 s | 17 / 9 / 4 | 0.6 / 0.9 / 1.3 | 68 % |
| oracle (test labels) | 17 / 10 / 4 | 0.5 / 0.8 / 0.8 | 100 % |

val_gen, 5 FA/UE-min

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 24 / 22 / 17 | 2.2 / 5.0 / 8.0 | 54 % |
| site + val bias correction, 60 s | 22 / 17 / 12 | 1.8 / 2.8 / 4.4 | 83 % |
| oracle (test labels) | 22 / 20 / 13 | 1.8 / 3.4 / 4.2 | 100 % |

munich, 1 FA/UE-min

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 19 / 11 / 5 | 1.3 / 0.8 / 0.8 | 54 % |
| site + val bias correction, 60 s | 16 / 11 / 5 | 0.9 / 0.9 / 1.1 | 59 % |
| oracle (test labels) | 15 / 11 / 5 | 0.5 / 0.8 / 0.9 | 100 % |

munich, 5 FA/UE-min

| threshold | recall % | FA/UE-min | FA within budget (cells %) |
|---|---|---|---|
| val-fixed | 19 / 17 / 13 | 1.3 / 2.3 / 3.0 | 100 % |
| site + val bias correction, 60 s | 25 / 17 / 16 | 3.4 / 2.5 / 4.4 | 80 % |
| oracle (test labels) | 21 / 18 / 15 | 2.1 / 2.8 / 4.2 | 100 % |

- **With per-site calibration the ensemble reaches oracle-level recall at about the budget**
  (val_gen at the 5 budget: 22 / 17 / 12 % at 1.8 / 2.8 / 4.4 FA, 83 % of cells within).

**CPU latency** (single thread, 64 UEs):
- hybrid TCN forward + its input features: 0.58 ms per UE (37 ms per call);
- stage-1 features + 3 LightGBM boosters: 2.0 ms per UE, of which the features are 1.8 ms.
  My feature code recomputes 1.3 s windows each call, so incremental features would cut
  this a lot;
- the ensemble shares the stage-1 features between its two members: ≈ 2.6 ms per UE as
  measured (≈ 170 ms per 10 ms step for 64 UEs on one thread; 8 UEs: ≈ 25 ms). Real time
  at 10 ms needs incremental features and a few threads, or a 20–50 ms decision period.

### 7.24 Last improvements, decided in advance, then the freeze

A fixed list of four experiments, decided before any of them ran (to limit tries on the
same selection splits). Rule: keep a change only if its gain on the corrected score exceeds
the seed spread. Corrected rule; test_etoile reported as dev only.

**1. LightGBM-all on the onset-window target** (`lgb_variants.py targets`; the stage-1
parameters, 3 seeds; the tolerance band = sample weight 0):

| LightGBM-all, target | val | val_gen | val_shift | corrected | test_etoile (dev) |
|---|---|---|---|---|---|
| exact (in drop at t+h) | 0.292 ± 0.000 | 0.087 ± 0.000 | 0.068 ± 0.004 | **0.1201 ± 0.0021** | 0.094 ± 0.002 |
| window (onset in (t, t+h], tol 2) | 0.387 ± 0.004 | 0.109 ± 0.001 | 0.092 ± 0.003 | **0.1572 ± 0.0026** | 0.114 ± 0.003 |

Kept: **+0.037, about 15 × the seed spread.** The window target helps LightGBM even more
than it helped the TCN (+0.022), on every split, including munich (0.068 → 0.092) and
etoile (dev 0.094 → 0.114).

**2. Causal ensembles of LightGBM-window with the best networks** (`ensemble.py --lgb window
--nets tcn_win2_handabs_gen_geo tcn_win2_gen_geo`; LightGBM seed s paired with network seed
s; rank = the fixed val-CDF table):

| model | weights | val | val_gen | val_shift | corrected (geometric) | test_etoile (dev) |
|---|---|---|---|---|---|---|
| lgb_window | - | 0.387 ± 0.004 | 0.109 ± 0.001 | 0.092 ± 0.003 | **0.1572 ± 0.0026** | 0.114 ± 0.003 |
| tcn_win2_handabs_gen_geo | - | 0.320 ± 0.012 | 0.114 ± 0.006 | 0.083 ± 0.019 | **0.1438 ± 0.0066** | 0.052 ± 0.010 |
| tcn_win2_gen_geo | - | 0.310 ± 0.024 | 0.086 ± 0.009 | 0.057 ± 0.004 | **0.1147 ± 0.0040** | 0.040 ± 0.010 |
| lgb_window+tcn_win2_handabs_gen_geo (prob) | 0.6/0.4 | 0.414 ± 0.006 | 0.146 ± 0.005 | 0.125 ± 0.007 | **0.1961 ± 0.0027** | 0.109 ± 0.011 |
| lgb_window+tcn_win2_handabs_gen_geo (rank) | 0.7/0.3 | 0.411 ± 0.004 | 0.132 ± 0.004 | 0.112 ± 0.005 | **0.1824 ± 0.0047** | 0.101 ± 0.008 |
| lgb_window+tcn_win2_handabs_gen_geo+tcn_win2_gen_geo (prob) | 0.6/0.3/0.1 | 0.420 ± 0.003 | 0.148 ± 0.002 | 0.128 ± 0.006 | **0.1994 ± 0.0027** | 0.114 ± 0.008 |
| lgb_window+tcn_win2_handabs_gen_geo+tcn_win2_gen_geo (rank) | 0.6/0.3/0.1 | 0.409 ± 0.007 | 0.130 ± 0.004 | 0.113 ± 0.006 | **0.1817 ± 0.0039** | 0.099 ± 0.011 |

Kept: **LightGBM-window + hybrid-window, probability average 0.6 / 0.4: 0.1961 ± 0.0027**
(+0.039 over LightGBM-window). It needs no lookup table. The weight curve is flat at
0.6–0.7 (0.1961 / 0.1942). Leave-one-split-out picks 0.6 every time and beats both members
on every held-out split: val 0.414 (0.387, 0.320), val_gen 0.146 (0.109, 0.114), munich
0.125 (0.092, 0.083). The three-member version (0.1994) adds +0.003, within the spread, for
twice the network cost: not kept.

**3. Self-supervised pretraining of the best network** (`--pretrain 5`, the epoch count
fixed before the run; Kaggle, 3 seeds): `tcn --hand abs --target window --tol 2 --pretrain 5`
**0.1336 ± 0.0048** vs 0.1438 ± 0.0066 without it (val 0.340, val_gen 0.112, munich 0.063 vs
0.083). Not kept: no gain, and munich is worse.

**4. Scene learning curve** (LightGBM-window, train + the first 5 / 10 / 20 generated scenes
of train_gen, 2 runs per scene, 3 seeds):

| generated scenes in training (+ 10 canyon runs) | val | val_gen | val_shift | corrected | test_etoile (dev) |
|---|---|---|---|---|---|
| 5 (10 runs) | 0.416 ± 0.001 | 0.060 ± 0.001 | 0.084 ± 0.003 | **0.1282 ± 0.0026** | 0.106 ± 0.003 |
| 10 (20 runs) | 0.409 ± 0.002 | 0.075 ± 0.002 | 0.084 ± 0.001 | **0.1373 ± 0.0010** | 0.106 ± 0.005 |
| 20 (40 runs) | 0.387 ± 0.004 | 0.109 ± 0.001 | 0.092 ± 0.003 | **0.1572 ± 0.0026** | 0.114 ± 0.003 |

- **Still rising at 20 scenes** (+0.009 from 5 to 10, +0.020 from 10 to 20). The gain is
  on val_gen (0.060 → 0.075 → 0.109), the generated-scene distribution. Munich moves less
  (0.084 → 0.092); val dips (0.416 → 0.387) as the canyon share of the training set falls.
- **Cost of 20 more scenes** (40 runs): ≈ 14.5 min per run on one GPU (phase1-data.md) →
  ≈ 9.7 GPU-hours, ≈ 5 h of wall time on 2× T4 (one Kaggle version), then a retrain of the
  final model (≈ 1.5 h GPU + 10 min CPU). Not generated.

**Freeze.** Final phase-1 model: **per seed s, p = 0.6 · LightGBM-window(s) + 0.4 · hybrid
TCN(s)** (`tcn --hand abs --target window --tol 2`), s = 0, 1, 2. No further model changes
before the final exam.

### 7.25 Conformal calibration of the final model

`beam/model/conformal_ens.py`. Split-conformal prediction sets for the frozen ensemble (§7.24),
α = 0.1, **calibrated on val only**, on its target (a drop onset within (t, t+h]), onset
subset (not in drop at t); mean over the 3 seeds; % per horizon h = 100 / 200 / 300 ms.

**Class-conditional (Mondrian)**: one quantile per true class, so drops get their own
coverage guarantee:

| split | coverage, all | coverage, drops | coverage, no-drops | ambiguous {0, 1} | warning {1} |
|---|---|---|---|---|---|
| val | 90.0 / 90.0 / 90.0 | 90.1 / 90.1 / 90.0 | 90.0 / 90.0 / 90.0 | 9.1 / 12.4 / 14.4 | 10.7 / 11.2 / 11.8 |
| val_gen | 77.4 / 77.7 / 77.9 | 87.8 / 86.7 / 84.9 | 77.3 / 77.5 / 77.6 | 12.0 / 17.4 / 19.5 | 23.5 / 23.9 / 24.1 |
| val_shift | 85.4 / 86.2 / 87.4 | 79.4 / 81.9 / 80.0 | 85.4 / 86.2 / 87.5 | 10.7 / 14.0 / 16.2 | 14.8 / 14.2 / 13.1 |
| test_seen | 91.0 / 90.9 / 90.9 | 91.0 / 89.9 / 89.0 | 91.0 / 90.9 / 90.9 | 7.7 / 9.8 / 11.7 | 9.7 / 10.2 / 10.6 |
| test_cars | 91.7 / 91.7 / 91.8 | 88.9 / 89.9 / 91.9 | 91.7 / 91.7 / 91.8 | 8.8 / 11.8 / 13.2 | 8.7 / 9.1 / 9.3 |
| test_etoile (dev) | 72.8 / 75.0 / 76.9 | 70.0 / 69.8 / 69.5 | 72.9 / 75.2 / 77.5 | 14.6 / 17.8 / 20.1 | 27.8 / 26.0 / 24.2 |

**Marginal** (one quantile for both classes), for reference:

| split | coverage, all | coverage, drops | coverage, no-drops | ambiguous {0, 1} | warning {1} |
|---|---|---|---|---|---|
| val | 90.0 / 90.0 / 90.0 | 0.0 / 0.0 / 0.4 | 90.9 / 91.8 / 92.7 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| val_gen | 77.6 / 78.3 / 78.9 | 0.0 / 0.0 / 0.0 | 78.7 / 80.5 / 82.2 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| val_shift | 86.2 / 87.8 / 89.5 | 0.0 / 0.0 / 0.0 | 86.6 / 88.7 / 90.8 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| test_seen | 91.1 / 91.1 / 91.0 | 0.0 / 0.0 / 0.0 | 91.9 / 92.6 / 93.2 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| test_cars | 91.9 / 92.1 / 92.2 | 0.0 / 0.0 / 0.0 | 92.5 / 93.2 / 93.9 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |
| test_etoile (dev) | 72.8 / 74.9 / 76.4 | 0.0 / 0.0 / 0.0 | 74.7 / 78.7 / 82.1 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 |

- **Marginal sets are useless for a rare event.** With 1–3 % positives, the 90 % quantile is
  reached by covering the negatives alone: every set is {0} and no drop is ever covered.
  Only the Mondrian sets are meaningful.
- **Mondrian coverage holds where the calibration distribution holds:** val 90.0 % for both
  classes (by construction, up to autocorrelation); test_seen and test_cars 89–92 %.
- **Under scene shift it under-covers:** val_gen drops 85–88 % / no-drops 77 %; munich
  drops 79–82 % / no-drops 85–87 %; etoile (dev) 70 % / 73–77 %. The ensemble is more
  confident than it should be on new scenes, the same drift as the alarm thresholds (§7.21).
- **For deployment:** conformal quantiles should be recalibrated per site, like the
  thresholds (first minute of local data, observed drops, val bias correction). Not done
  here; it is a calibration, not a model change, and can follow the final exam.

### 7.26 Final-exam protocol (ready for approval, not run)

`test_etoile_final` (etoile scene, unseen during development: never loaded so far;
`data.load_split` refuses it without `final=True`) is evaluated **once**, with everything
below fixed in advance.

**Model (frozen, §7.24).** Per seed s ∈ {0, 1, 2}: p = 0.6 · LightGBM-window(s) + 0.4 ·
hybrid TCN(s).
- LightGBM-window: `models/lgb_window_gen_seed<s>_h<h>.txt`, the 62 stage-1 features, one
  booster per horizon.
- Hybrid TCN: `models/stage2_tcn_win2_handabs_gen_geo_seed<s>.pt` + `.config.json`; its
  hand-feature standardization is stored in the checkpoint.
- The result of every metric is the mean ± std over the 3 seeds. No retraining, no
  threshold or weight change after the freeze.

**Frozen calibration** (`final_exam.py freeze`, val only → `beam/model/final_frozen.json`,
committed before the exam):
- val-fixed alarm thresholds per seed and horizon for 1 and 5 false alarms/UE-min (exact
  event metric);
- the observed / true false-alarm bias ratio on val (for per-site calibration);
- the Mondrian conformal quantiles (α = 0.1).

**Metrics, per horizon 100 / 200 / 300 ms:**
1. **Primary:** onset normalized AP of the exact target (in drop at t+h, not in drop at t),
   the corrected rule's metric. Also its mean over horizons.
2. The window metric (onset within (t, t+h]).
3. Event recall and realized false alarms/UE-min at the val-fixed thresholds, at 1 and 5
   FA/UE-min.
4. **Per-site calibration** (§7.21): a threshold calibrated on the first 60 s of one etoile
   run, observed drops only, bias-corrected; tested on the other runs; every run takes a
   turn.
5. Mondrian conformal coverage (drops / no-drops) with the val quantiles.

**One command** (after your OK; about 15 min on CPU, 4 threads):

```bash
BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py exam \
    --split test_etoile_final --approved
```

It writes `experiments/results/phase1_4/final_exam_test_etoile_final.json` and prints the
table. A dry run of the same command on `test_etoile` (dev; `--split test_etoile`, no
`--approved`) checks the pipeline beforehand.

**Dry run on test_etoile (dev)**, done 2026-12-25 with the frozen files (`final_exam.py exam`):

| h ms | onset norm AP | window norm AP | val-fixed @1 recall / FA | @5 | site-calibrated @1 | @5 | Mondrian coverage drops / no-drops |
|---|---|---|---|---|---|---|---|
| 100 | 0.070 ± 0.010 | 0.074 ± 0.009 | 4 % / 0.2 | 20 % / 6.9 | 6 % / 0.8 | 13 % / 3.1 | 70 % / 73 % |
| 200 | 0.118 ± 0.010 | 0.125 ± 0.011 | 4 % / 0.5 | 15 % / 6.9 | 5 % / 0.7 | 11 % / 3.4 | 70 % / 75 % |
| 300 | 0.138 ± 0.014 | 0.148 ± 0.014 | 4 % / 0.4 | 15 % / 6.2 | 5 % / 0.9 | 12 % / 4.2 | 69 % / 78 % |

The mean over horizons (0.109 ± 0.011) equals the cached-prediction result of §7.24, so the
exam pipeline (raw models → features → boosters + TCN → ensemble) is checked end to end. On
this open scene the val-fixed 5 FA threshold overshoots (6–7 FA/UE-min); per-site
calibration holds the budget (3.1–4.2 FA) at 11–13 % recall.

**What the exam can and cannot say.** It measures transfer to an unseen open scene type
(etoile: a large roundabout). The development results predict a large drop from the canyon
numbers (test_etoile dev: ensemble ≈ 0.11 onset normalized AP vs 0.39–0.41 on val). A
result in that range would confirm phase 1 as "canyon-grade, transfer-limited"; a much
lower one would mean the dev split was optimistic.

### 7.27 Recommended final phase-1 model

**LightGBM-window + hybrid TCN, probability average 0.6 / 0.4** (frozen in §7.24; per seed
s: LightGBM on the 62 stage-1 features with the onset-window target, and `tcn --hand abs
--target window --tol 2`).

- **Score.** Corrected selection score **0.1961 ± 0.0027**, the best of everything tried:
  LightGBM-window 0.1572, hybrid TCN 0.1438, LightGBM-all 0.1202, TCN 0.0923. Per split:
  val 0.414, val_gen 0.146, munich 0.125; etoile (dev) 0.109. Robust in the weight and in
  leave-one-split-out (§7.24).
- **Recall at a false-alarm budget** (val-fixed thresholds, h = 100 / 200 / 300 ms):
  - val: 22 / 19 / 11 % at 1 FA/UE-min and 42 / 32 / 27 % at 5, against 14 / 13 / 10 % and
    30 / 28 / 27 % for LightGBM-window;
  - munich: 12 / 8 / 3 % and 27 / 19 / 13 %.
- **False alarms on new scenes need per-site calibration.**
  - With val-fixed thresholds, val_gen realizes 10 FA/UE-min at the 5 budget and etoile
    (dev) 6–7.
  - With 60 s of local data (observed drops, val bias ratio), val_gen gets 4.1 / 3.7 / 4.3
    FA at 19 / 11 / 8 % recall, which is the oracle threshold's recall (19 / 12 / 9 %);
    munich gets 4.5 / 4.3 / 4.6 FA at 25 / 17 / 13 % (oracle 27 / 18 / 13 %).
  - Deploy with per-site thresholds, not val-fixed ones.
- **Coverage.** Mondrian conformal sets cover 90 % on canyon scenes and 70–88 % on new
  scenes (§7.25); recalibrate per site as for the thresholds.
- **CPU latency** (single thread, 64 UEs): about 2.6 ms per UE as measured. The shared
  stage-1 features take 1.8 ms of that with non-incremental code, the LightGBM boosters
  0.2 ms and the TCN 0.6 ms. For 8 UEs that is ≈ 25 ms per decision; real time at a 10 ms
  period needs incremental features (or a 20–50 ms decision period).
- **Why not a single model.** LightGBM-window alone is simpler and only 0.04 lower; the
  network adds recall on val / val_gen and munich robustness for 0.6 ms per UE. If
  simplicity matters more than 0.04, LightGBM-window is the fallback.
- **Final exam:** protocol §7.26, one command, pending your approval.

### 7.28 40 instead of 20 generated training scenes: not kept (2026-12-26)

Same frozen recipe, no new tuning; only the training data changes: train + train_gen (20
generated scenes) against train + train_gen + **train_gen2** (20 more: gen_1020–1039, run seeds
640–679, generated on Kaggle, 40/40 runs PASS; SNR-drop 6.2 %, LOS-lost 22.8 % of UE-steps).
LightGBM-window retrained locally, the hybrid TCN on Kaggle (3 seeds each). Decision rule,
committed before the ensemble scores were computed (`compare_gen40.py`): keep the 40-scene
model only if the mean gain in the corrected score exceeds the larger of the two seed stds.

| model | scenes | val | val_gen | munich (val_shift) | corrected (geometric) | test_seen | test_cars | etoile (dev) |
|---|---|---|---|---|---|---|---|---|
| LightGBM-window | 20 | 0.387 | 0.109 | 0.092 | **0.1572 ± 0.0026** | 0.372 | 0.349 | 0.114 |
| LightGBM-window | 40 | 0.353 | 0.117 | 0.080 | 0.1486 ± 0.0036 | 0.343 | 0.333 | 0.113 |
| hybrid TCN | 20 | 0.320 | 0.114 | 0.083 | **0.1438 ± 0.0066** | 0.372 | 0.310 | 0.052 |
| hybrid TCN | 40 | 0.325 | 0.131 | 0.056 | 0.1334 ± 0.0127 | 0.349 | 0.256 | 0.081 |
| **ensemble 0.6 / 0.4** | **20 (frozen)** | 0.414 | 0.146 | 0.125 | **0.1961 ± 0.0027** | 0.431 | 0.391 | 0.109 |
| ensemble 0.6 / 0.4 | 40 | 0.402 | 0.159 | 0.100 | 0.1850 ± 0.0179 | 0.411 | 0.353 | 0.128 |

- **Gain −0.011 (per seed −0.034 / +0.013 / −0.013), seed spread 0.018: the 20-scene model
  stays frozen.** The 20-scene row reproduces the frozen score, so the comparison is like for
  like.
- What changes is the mix: more generated scenes help on generated scenes (val_gen +0.013) and
  hurt on the canyon (val −0.012) and munich (−0.025). With 80 of 90 training runs generated,
  the canyon runs weigh half as much as before. Both members show the same pattern on
  val_gen and munich.
- etoile (dev) goes up (+0.019, seeds overlap). It is reported, **not used**: choosing on it would
  turn the dev split into a selection split.
- One of the nine 40-scene boosters (seed 2, h = 100 ms) reached 2000 iterations without early
  stopping. The recipe was not changed for it.
- A re-weighting of the sources or more diverse scenes might use the extra data better; that is
  new tuning and was not tried.

**Final exam: ready, not run.** The model of §7.27 is unchanged, and so are
`final_frozen.json` and the command of §7.26. All 15 model files are present (9 boosters, 3
networks, 3 configs; sha256 of their concatenation in that order starts with `db4b72b32f738a7d`).
test_etoile_final has never been loaded. Command, to run only after approval:

```bash
BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py exam --split test_etoile_final --approved
```

### 7.29 Final exam: test_etoile_final, run once (2026-12-26)

Approved by the user, run once from main 99715a3 with the frozen 20-scene model of §7.27 and the
protocol of §7.26 (just before, the same code reproduced the etoile dev dry run exactly).
**Nothing was changed afterwards, and nothing will be tuned on this result.**

**Onset normalized AP, mean over horizons: 0.1220 ± 0.0103** (3 seeds). Mean ± std over seeds:

| h ms | onset norm AP | window norm AP | val-fixed @1: recall / FA per UE-min | val-fixed @5 | site-calibrated @1 | site-calibrated @5 | Mondrian coverage drops / no-drops |
|---|---|---|---|---|---|---|---|
| 100 | 0.090 ± 0.002 | 0.098 ± 0.004 | 7 % / 0.7 | 21 % / 6.3 | 8 % / 1.1 | 14 % / 3.4 | 73 % / 76 % |
| 200 | 0.134 ± 0.015 | 0.143 ± 0.012 | 5 % / 1.0 | 17 % / 5.4 | 5 % / 0.9 | 12 % / 3.9 | 73 % / 78 % |
| 300 | 0.142 ± 0.015 | 0.150 ± 0.011 | 3 % / 0.9 | 13 % / 5.2 | 3 % / 1.0 | 12 % / 4.1 | 73 % / 80 % |

- In line with etoile dev (0.109 ± 0.011) and munich (0.125): no sign that the dev split was overfitted.
- **Well below the canyon** (val 0.414): the model carries over only weakly to a scene of another kind.
  It finds 3–8 % of the drops at 1 false alarm per UE-minute and 12–21 % at 5.
- Per-site calibration keeps the false alarms within budget (0.9–1.1 at 1, 3.4–4.1 at 5).
- The conformal sets cover 73 % of the drops instead of the nominal 90 %: they need recalibration on a new site.
