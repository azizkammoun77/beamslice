# Resume notes (last update 2026-12-26 ~00:30, stopped by the user)

Two work streams. Local jobs were stopped cleanly; every finished output is kept (gitignored
under `data/` and `experiments/results/`). The Kaggle generation run keeps going.

## A. Phase 2b, second gNB (branch `wip/phase2-2gnb`, this branch) — updated 2026-12-26 00:2x

**Done** (outputs gitignored under `experiments/results/phase2/` and `experiments/phase2/traces/`)
- Feasibility, static-association check, doc §8.1–8.2 (as before).
- 10 ms Sionna traces of run 0 for opp_x0 and opp_x50 (`results/phase2/second_gnb/test_cars_run0_every1_*_0-1400.npz`).
- ns-3 traces with predictor alarms for both positions (`experiments/phase2/traces/test_cars_2gnb_{opp_x0,opp_x50}_seed{0,1,2}.csv`).
- Calibration runs + offsets (`results/phase2/2gnb/calib/offsets_run{1,2,3}.csv`).
- Trace-level estimates (window: `estimate_2gnb.py`; full runs, 16 UEs: `estimate_full.py`), reported to the user.
- Stage 1 at opp_x50: **30 of 36 runs** done (`results/phase2/2gnb/stage1/opp_x50/`).

**Interrupted / failed**
- Stage 1 opp_x50: 6 runs missing (dupall seed 3, dupsel_predictor seed 3, single seed 3,
  ho reactive/oracle/predictor seed 3). Partial outputs of the two killed runs were removed;
  the script skips finished runs.
- **Calibration verify never ran**: an empty `--staticG2=` was rejected by ns-3 (fixed in
  `run_2gnb.sh`: the option is passed only when STATIC_G2 is set). Stage-1 runs did use the
  offsets, but their accuracy is unchecked → run verify first; if the per-link error is large,
  the stage-1 numbers must be redone.
- Stage 1 opp_x0 (trimmed, 15 runs): not started.

**Next commands** (repo root, one heavy job at a time, 2 threads)
```bash
# 1. calibration check (3 ns-3 runs, ~15 min) and per-link errors
experiments/phase2/run_2gnb.sh verify 1 2 3
for s in 1 2 3; do ~/venvs/ns3ml/bin/python experiments/phase2/calib_offsets2.py verify \
    --sinr experiments/results/phase2/2gnb/verify/sinr_verify_run$s.csv \
    --trace experiments/phase2/traces/test_cars_2gnb_opp_x0_seed$((s-1)).csv \
    --out experiments/results/phase2/2gnb/verify/verify_run$s.csv; done
# 2. finish stage 1 at opp_x50 (6 runs, ~35 min), then opp_x0 trimmed (15 runs, ~1.3 h)
POS=opp_x50 STATIC_G2=0,1,1,0,1,0 experiments/phase2/run_2gnb.sh stage1 1 2 3
POS=opp_x0  STATIC_G2=1,1,1,0,1,0 experiments/phase2/run_2gnb.sh stage1 1 2 3
# 3. tables
for p in opp_x50 opp_x0; do ~/venvs/ns3ml/bin/python experiments/phase2/aggregate_2gnb.py \
    experiments/results/phase2/2gnb/stage1/$p; done
```
Then: doc §8.3 results, stage 2 sensitivities only where they could change the conclusion,
munich feasibility check.

**Provisional stage-1 results at opp_x50** (30/36 runs, calibration unverified; URLLC SLA
violation % of 100 ms windows, mean ± std over seeds):
single 28.1 ± 4.2 (2 seeds) | static association 4.9 ± 5.5 | DC switching reactive 7.3 ±
4.4, oracle 6.6 ± 4.4, predictor 6.6 ± 5.1 | selective duplication reactive 9.4, oracle 9.4,
predictor 6.2 (2 seeds) | always-on duplication 0.0 (gNB-2 PRB 1.3 % vs 0.2–0.3 % selective) |
handover 50 ms reactive 21.4, oracle 19.3, predictor 29.2 (11–16 pp of windows violated by the
switches themselves; 7.3 pp by false-alarm switches for the predictor). eMBB 14.6 and mMTC 0.0
in every case. Oracle vs reactive DC: −0.7 pp, inside the seed spread.

## B. 20 extra scenes and the retraining (branch `wip/gen40`, worktree `~/projects/beamslice-gen40`)

**Done**: Kaggle generation complete (40/40 runs PASS, 6.3 h on T4 x2), downloaded to
`~/Downloads/kaggle_gen2`, merged into `data/raw/beam/full/train_gen2.h5` (local data check
PASS: SNR-drop 6.2 %, LOS-lost 22.8 %), Kaggle dataset `beamslice-phase1` new version with
`train_gen2.h5` (9 files, never test_etoile_final). The worktree `~/projects/beamslice-gen40`
(wip/gen40) shares `data/raw/beam` and `experiments/results` with the main checkout by symlinks.

**Finished (COMPLETE at 01:23 local, not yet downloaded)**: Kaggle training notebook `abdelazizkammoun/notebookbf0207fe85` version 4,
`SPECS = ['tcn --hand abs --target window --tol 2 --train-splits train train_gen train_gen2']`,
seeds 0–2, REPO_REF wip/gen40, tag `tcn_win2_handabs_gen40_geo` (started 22:18 Kaggle time).

**Next commands** (the run is complete: start here)
```bash
mkdir -p ~/Downloads/kaggle_v8
~/venvs/ns3ml/bin/kaggle kernels output abdelazizkammoun/notebookbf0207fe85 -p ~/Downloads/kaggle_v8
cd ~/projects/beamslice-gen40
cp -rn ~/Downloads/kaggle_v8/results/phase1_4/. experiments/results/phase1_4/
~/venvs/ns3ml/bin/python beam/model/tracking.py merge ~/Downloads/kaggle_v8/mlruns
# LightGBM-window on 40 scenes (local, heavy: only when no other heavy job runs)
BEAMSLICE_THREADS=2 ~/venvs/ns3ml/bin/python beam/model/lgb_variants.py targets --only window \
    --train-splits train train_gen train_gen2
```
Then compare the 0.6/0.4 ensemble on `_gen40` files (ensemble.load_preds(..., suffix="_gen40"),
net `tcn_win2_handabs_gen40_geo`) with the frozen 0.1961 ± 0.0027 under the corrected rule;
keep only if the gain exceeds the seed spread; then re-freeze and ask the user for the exam.
Never load test_etoile_final.
