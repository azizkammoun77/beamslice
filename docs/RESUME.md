# Resume notes (2026-12-25 evening, stopped by the user)

Two work streams. Local jobs were stopped cleanly; every finished output is kept (gitignored
under `data/` and `experiments/results/`). The Kaggle generation run keeps going.

## A. Phase 2b, second gNB (branch `wip/phase2-2gnb`, this branch)

**Done**
- Feasibility (doc §8.1): opp_x0 98.7 % usable but a static near-side rule already removes
  92 % of the outage → too easy; opp_x50 is the honest test case (static ≥ gNB 1 alone 6.46 %,
  perfect switching 2.42 %). Caveat in the doc: positions chosen on the replayed runs.
- Two-gNB ns-3 program `sim/beamslice-2gnb` (built: `build-opt/scratch/beamslice-2gnb/`),
  strategies single / static / ho / dcswitch / dupsel / dupall, triggers reactive (observed
  drop + 10 ms) / oracle / predictor, switch attribution, PRB cost. Doc §8.2.
- 10 ms Sionna trace of opp_x0 (run 0): `experiments/results/phase2/second_gnb/test_cars_run0_every1_opp_x0_0-1400.npz`.
- Frozen-model predictions on test_cars cached: `.../second_gnb/pred_test_cars_frozen.npz`.
- Exported ns-3 traces opp_x0, 3 predictor seeds: `experiments/phase2/traces/test_cars_2gnb_opp_x0_seed{0,1,2}.csv`
  (predictor at h = 200 ms, per-site threshold on run 2: run-0 event recall 0.28–0.33,
  1.4–1.8 FA/UE-min, alarm share ≈ 0.6–0.9 %).
- ns-3 calibration runs (no trace, 3 seeds) and per-link offsets:
  `experiments/results/phase2/2gnb/calib/offsets_run{1,2,3}.csv`.

**Interrupted**
- 10 ms Sionna trace of opp_x50 (was at step 300/1400; it saves only at the end, so it
  restarts from 0, ≈ 1.3 h at 2 threads).

**Not started**
- Trace-level estimate for opp_x50 (report it to the user BEFORE the ns-3 stage 1).
- Calibration verification (`verify`), stage 1 at opp_x50 (full, 12 cases) and opp_x0
  (trimmed, 5 cases), stage 2 sensitivities, doc §8.3 results, munich feasibility check.

**Next commands** (one heavy job at a time, 2 threads; run from the repo root)
```bash
export OMP_NUM_THREADS=2 DRJIT_NUM_THREADS=2
# 1. opp_x50 10 ms trace (~1.3 h)
taskset -c 0,1 ~/venvs/sionna/bin/python experiments/phase2/second_gnb.py trace \
    --run 0 --every 1 --offset 0 --stop 1400 --only opp_x50
# 2. export its ns-3 traces (minutes: predictions are cached)
BEAMSLICE_THREADS=2 taskset -c 0,1 ~/venvs/ns3ml/bin/python experiments/phase2/export_trace2.py \
    --out-dir experiments/phase2/traces --pos opp_x50
# 3. trace-level estimate (seconds) -> report to the user; prints STATIC_G2=...
~/venvs/ns3ml/bin/python experiments/phase2/estimate_2gnb.py --pos opp_x50
~/venvs/ns3ml/bin/python experiments/phase2/estimate_2gnb.py --pos opp_x0 --thr -5
# 4. calibration check (3 ns-3 runs, ~15 min), then verify both links
experiments/phase2/run_2gnb.sh verify 1 2 3
~/venvs/ns3ml/bin/python experiments/phase2/calib_offsets2.py verify \
    --sinr experiments/results/phase2/2gnb/verify/sinr_verify_run1.csv \
    --trace experiments/phase2/traces/test_cars_2gnb_opp_x0_seed0.csv
# 5. stage 1 (36 + 15 runs, ~10 min each, 2 in parallel)
POS=opp_x50 STATIC_G2=<from step 3> experiments/phase2/run_2gnb.sh stage1 1 2 3
POS=opp_x0  STATIC_G2=1,1,1,1,1,1   experiments/phase2/run_2gnb.sh stage1 1 2 3
~/venvs/ns3ml/bin/python experiments/phase2/aggregate_2gnb.py experiments/results/phase2/2gnb/stage1/opp_x50
~/venvs/ns3ml/bin/python experiments/phase2/aggregate_2gnb.py experiments/results/phase2/2gnb/stage1/opp_x0
```
Note: the verify step uses the opp_x0 trace (gNB-1 offsets do not depend on the gNB-2
position; the gNB-2 offsets cancel ns-3's own gNB-2 geometry).

## B. 20 extra scenes and the retraining (branch `wip/gen40`)

**Running**: Kaggle kernel `abdelazizkammoun/beamslice-gen-train-gen2` (private, T4 x2,
REPO_REF wip/gen40): split `train_gen2` = gen_1020–1039, run seeds 640–679. 22/40 runs saved
at 19:40; ≈ 19 min per run per GPU → done ≈ 22:30. Pre-flight passed (positions 40/40,
2 short runs + data check + merge).

**Next commands** (when `kaggle kernels status` says COMPLETE)
```bash
git switch wip/gen40
mkdir -p ~/Downloads/kaggle_gen2
~/venvs/ns3ml/bin/kaggle kernels output abdelazizkammoun/beamslice-gen-train-gen2 -p ~/Downloads/kaggle_gen2
~/venvs/sionna/bin/python beam/colab/run_plan.py --out-dir data/raw/beam/full \
    --splits train_gen2 --merge-from ~/Downloads/kaggle_gen2
~/venvs/sionna/bin/python beam/tests/preflight_data.py data/raw/beam/full/train_gen2.h5
```
Then, same recipe, no new tuning: new version of the Kaggle dataset `beamslice-phase1` with
`train_gen2.h5` added (never `test_etoile_final.h5`); Kaggle training notebook with
`SPECS = ['tcn --hand abs --target window --tol 2 --train-splits train train_gen train_gen2']`,
`REPO_REF = 'wip/gen40'` (tag `tcn_win2_handabs_gen40_geo`); locally
`BEAMSLICE_THREADS=2 ~/venvs/ns3ml/bin/python beam/model/lgb_variants.py targets --only window --train-splits train train_gen train_gen2`
(files `lgb_window_gen40_*`). Keep the 40-scene model only if its corrected score beats the
frozen 0.1961 ± 0.0027 by more than the seed spread; then re-freeze and ask the user for the
exam. Never load test_etoile_final.
