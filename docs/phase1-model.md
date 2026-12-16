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
