# Baseline v1 — phase 0 reference result

Frozen reference for the phase-0 (step 0.6) 3-slice baseline: no AI, no slice
quotas, static sharing under the OFDMA Proportional-Fair scheduler. Later
controllers (reactive, proactive, BeamSlice, oracle) are compared against this.

## Config
- Simulator: `sim/beamslice-baseline/beamslice-baseline.cc`, optimized build (`build-opt`).
- 28 GHz / 100 MHz, one BWP, numerology 3; 3GPP UMi Street Canyon; ideal CellScan BF.
- Slices: URLLC 6 (DL, 200 B / 2 ms), eMBB 6 × 25 Mb/s (DL), mMTC 30 (UL, 100 B / 100 ms).
- Calibration defaults: `ueTxPower=23 dBm`, `rlcBufferBytes=65536`,
  `rlcReorderingTimerMs=10`, plus `--sensorSpanM=100`.
- 5 seeds (`--RngRun=1..5`), `--simTime=3000ms`.

## How to reproduce
```bash
BIN=~/ns-allinone-3.48/ns-3.48/build-opt/scratch/beamslice-baseline/ns3.48-beamslice-baseline-optimized
for s in 1 2 3 4 5; do
  $BIN --simTime=3000ms --sensorSpanM=100 --RngRun=$s --simTag=seed$s \
       --outDir=experiments/results/baseline
done
python experiments/aggregate_baseline.py --dir experiments/results/baseline
```

## Result (mean ± std over 5 seeds)
`baseline_summary.csv` / `baseline_summary.png`.

| slice | throughput (Mb/s) | p99 delay (ms) | loss (%) | SLA violation (%) |
|---|---|---|---|---|
| URLLC | 4.79 ± 0.00 | 4.06 ± 0.65 | 0.21 ± 0.06 | 44.6 ± 8.0 |
| eMBB | 149.8 ± 0.2 | 6.23 ± 3.50 | 0.23 ± 0.09 | 0.0 ± 0.0 |
| mMTC | 0.24 ± 0.00 | 13.1 ± 0.45 | 0.05 ± 0.12 | 0.8 ± 1.8 |

eMBB and mMTC pass almost always (not yet stressed — blockers/surges come in
phases 2–3). URLLC violates ~45 % of windows, driven by the loss criterion
(≥ 1 lost packet/window); that is the headroom radio prediction should recover.
p99 delay is the mean of per-window p99 across windows and seeds.
