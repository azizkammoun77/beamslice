#!/usr/bin/env bash
# Phase-2 go/no-go batch (docs/phase2-design.md §4): 5 controllers x seeds, 10 s trace window,
# per-seed calibration offsets (calib_offsets.py), 4 runs in parallel (4 threads).
#   experiments/phase2/run_gonogo.sh [seeds...]      (default 1 2 3)
set -u
cd "$(dirname "$0")/../.."
BIN=~/ns-allinone-3.48/ns-3.48/build-opt/scratch/beamslice-phase2/ns3.48-beamslice-phase2-optimized
TRACE=experiments/phase2/traces/test_cars_r0r1.csv
CAL=experiments/results/phase2/calib
OUT=experiments/results/phase2/gonogo
mkdir -p "$OUT"
SEEDS=${*:-1 2 3}
jobs=()
for s in $SEEDS; do
  for c in "static priority" "reactive priority" "oracle priority" "oracle mcs" "oracle both"; do
    set -- $c
    jobs+=("$s $1 $2")
  done
done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c '
  s=$0; pol=$1; lev=$2; tag=${pol}_${lev}
  [ -f '"$OUT"'/kpis_${tag}_run${s}.csv ] && [ -s '"$OUT"'/log_${tag}_run${s}.txt ] && grep -q "KPI CSV" '"$OUT"'/log_${tag}_run${s}.txt && exit 0
  nice '"$BIN"' --simTime=10000ms --sensorSpanM=100 --RngRun=$s --simTag=$tag --outDir='"$OUT"' \
    --traceFile='"$TRACE"' --traceOffsetMs=2000 --offsetFile='"$CAL"'/offsets_run${s}.csv \
    --policy=$pol --lever=$lev --mcsBackoff=4 --warnMs=200 --holdMs=200 \
    > '"$OUT"'/log_${tag}_run${s}.txt 2>&1
  echo "done $tag seed $s"'
