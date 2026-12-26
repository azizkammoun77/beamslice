#!/usr/bin/env bash
# Two-gNB go/no-go batches (docs/phase2-design.md §8), 10 s trace window (trace 2-12 s),
# PAR runs in parallel (default 2, one thread each). RngRun s pairs with the predictor of model seed s-1.
#   experiments/phase2/run_2gnb.sh calib  [seeds]   no trace, dupall: SINR of both links
#   experiments/phase2/run_2gnb.sh verify [seeds]   trace + offsets, dupall: SINR check
#   POS=opp_x50 STATIC_G2=0,1,0,0,1,0 experiments/phase2/run_2gnb.sh stage1 [seeds]
#                                                   main cases (STATIC_G2: per-robot static
#                                                   association, printed by estimate_2gnb.py)
#   SPB=ROUND_ROBIN POS=... run_2gnb.sh stage1     same cases, symbols per beam round robin
#   SUF=nearside CASES="static:oracle" POS=... STATIC_G2=... run_2gnb.sh stage1    a variant
#   experiments/phase2/run_2gnb.sh stage2 [seeds]   sensitivity cases (SENS="ho:25 ho:90 dc:0 dc:5")
set -u
cd "$(dirname "$0")/../.."
BIN=~/ns-allinone-3.48/ns-3.48/build-opt/scratch/beamslice-2gnb/ns3.48-beamslice-2gnb-optimized
TR=experiments/phase2/traces
CAL=experiments/results/phase2/2gnb/calib
POS=${POS:-opp_x0}                    # gNB-2 position of the trace
OUT=experiments/results/phase2/2gnb/$1
[ "$1" = stage1 ] || [ "$1" = stage2 ] && OUT=$OUT/$POS
[ -n "${SUF:-}" ] && OUT=${OUT}_$SUF     # SUF=nearside: variant folder
[ -n "${SPB:-}" ] && OUT=${OUT}_$SPB     # SPB=ROUND_ROBIN: beam-allocation check (own folder)
MODE=$1; shift
SEEDS=${*:-1 2 3}
mkdir -p "$OUT" "$CAL"
jobs=()
for s in $SEEDS; do
  case $MODE in
    calib|verify) jobs+=("$s dupall oracle 50 1") ;;
    stage1)
      if [ "$POS" = opp_x0 ]; then        # trimmed: the geometry is too easy (doc §8.1)
        jobs+=("$s single oracle 50 1" "$s static oracle 50 1" "$s dcswitch oracle 50 1" \
               "$s ho oracle 50 1" "$s dupall oracle 50 1")
      else                                # full set, the trace-level estimate's cases first
        jobs+=("$s static oracle 50 1")
        for st in dcswitch dupsel; do
          for tr in reactive oracle predictor; do jobs+=("$s $st $tr 50 1"); done
        done
        jobs+=("$s single oracle 50 1" "$s dupall oracle 50 1")
        for tr in reactive oracle predictor; do jobs+=("$s ho $tr 50 1"); done
      fi ;;
    stage2)
      for c in ${SENS:-}; do
        kind=${c%%:*}; v=${c##*:}
        for tr in reactive oracle predictor; do
          if [ "$kind" = ho ]; then jobs+=("$s ho $tr $v 1"); else jobs+=("$s ${DCSTRAT:-dcswitch} $tr 50 $v"); fi
        done
      done ;;
  esac
done
if [ -n "${CASES:-}" ]; then           # CASES="static:oracle dcswitch:reactive": only these
  jobs=(); for s in $SEEDS; do for c in $CASES; do jobs+=("$s ${c%%:*} ${c##*:} 50 1"); done; done
fi
printf '%s\n' "${jobs[@]}" | xargs -P "${PAR:-2}" -L 1 bash -c '
  s=$0; st=$1; tr=$2; ho=$3; xn=$4; mode='"$MODE"'
  tag=${st}_${tr}_ho${ho}_xn${xn}
  [ "$mode" = calib ] && tag=calib
  [ "$mode" = verify ] && tag=verify
  log='"$OUT"'/log_${tag}_run${s}.txt
  [ -s $log ] && grep -q "KPI CSV" $log && exit 0
  args="--traceFile='"$TR"'/test_cars_2gnb_'"$POS"'_seed$((s-1)).csv --traceOffsetMs=2000 --offsetFile='"$CAL"'/offsets_run${s}.csv"
  [ "$mode" = calib ] && args=""
  nice '"$BIN"' --simTime=10000ms --sensorSpanM=100 --RngRun=$s --simTag=$tag --outDir='"$OUT"' \
    $args --strategy=$st '"${STATIC_G2:+--staticG2=$STATIC_G2}"' --trigger=$tr --hoMs=$ho --xnMs=$xn --warnMs=200 --holdMs=200 '"${SPB:+--symPerBeam=$SPB}"' \
    > $log 2>&1
  echo "done $tag seed $s rc $?"'
