# Resume notes

(2026-12-26 afternoon: both branches are merged into main; the exam is approved; next work is §9 of
docs/phase2-design.md, trace level only.)

## Earlier notes (last update 2026-12-26 ~06:20, end of the autonomous night)

Nothing is running, locally or on Kaggle. Every planned step is finished; outputs are gitignored
under `experiments/results/`.

## A. Phase 2b, second gNB (branch `wip/phase2-2gnb`)

**Done**: calibration check, trace-level estimate with the reaction-delay sweep, stage 1 at `opp_x50`
(36 runs) and `opp_x0` (15 runs), plus two additions: near-side static association (3 runs) and the
round-robin beam-allocation check (36 runs). Results and conclusion: docs/phase2-design.md §8.3–8.4,
three figures in docs/figures/.

**Conclusion**: the second gNB is a go; prediction ≈ reactive (one 100 ms window of 96 per seed in ns-3,
0.11 pp in the estimate); static near-side association gives 0 violations without either.

**Not done, on purpose**: stage 2 (cannot change oracle vs reactive, §8.4 limits), munich feasibility and
the slicing-policy draft (only planned if prediction clearly beat reactive), RL.

**Tables and figures again** (no simulation)
```bash
for d in opp_x50 opp_x50_ROUND_ROBIN opp_x50_nearside opp_x0; do ~/venvs/ns3ml/bin/python \
    experiments/phase2/aggregate_2gnb.py experiments/results/phase2/2gnb/stage1/$d; done
~/venvs/ns3ml/bin/python experiments/phase2/estimate_full.py --pos opp_x50 --detect-ms 10 0 20 50 100 200 \
    --json experiments/results/phase2/2gnb/estimates/detect_opp_x50.json
~/venvs/ns3ml/bin/python experiments/phase2/why_reactive.py
~/venvs/ns3ml/bin/python experiments/phase2/figures_2gnb.py
```

## B. 40 training scenes (branch `wip/gen40`, worktree `~/projects/beamslice-gen40`)

**Done**: Kaggle retraining downloaded, LightGBM-window retrained locally, compared (`compare_gen40.py`,
docs/phase1-model.md §7.28 on that branch): 0.1850 ± 0.0179 against the frozen 0.1961 ± 0.0027 →
**not kept, the frozen 20-scene model stays**.

**Waiting for the user's approval** (test_etoile_final has never been loaded). From main:
```bash
BEAMSLICE_THREADS=4 ~/venvs/ns3ml/bin/python beam/model/final_exam.py exam --split test_etoile_final --approved
```

## Open decisions
1. Run the final exam?
2. Phase 2 direction, given that prediction adds almost nothing here (three candidate cases in §8.4).
3. Merge `wip/phase2-2gnb` and `wip/gen40` into main?
