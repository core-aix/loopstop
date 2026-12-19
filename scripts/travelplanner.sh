#!/bin/bash
# The TravelPlanner family: the 180 validation queries (60 each of three-, five- and
# seven-day trips), ten seeds, six scenarios, 60 rounds, one GPU with both models. Seeds 0
# to 2 ran over all 180 queries into one folder (travelplanner); seeds 3 to 5, 6 and 7,
# and 8 and 9 ran over four quarters of the queries
# (harness/benchmarks/travelplanner/tasks_s3_{a,b,c,d}.json, 45 queries each, the trip
# lengths balanced) into travelplanner-s3a .. -s8d, one folder per quarter and seed block.
# Needs data/TravelPlanner (harness/tools/fetch_travelplanner.sh). It changes to
# $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/travelplanner}
export MAXLEN=32768 MAX_SEQS=192
source $LOOP_ROOT/scripts/serve.sh
source $LOOP_ROOT/scripts/text_common.sh
cd $ROOT
# the checker's canary: the benchmark's annotated plans must pass
python -m harness.benchmarks.travelplanner.checker --canary || { echo SCORER_CANARY_FAILED; exit 1; }
gpu_monitor
start_both_models || { stop_servers; exit 1; }
run_six run_travelplanner.py travelplanner --n-tasks 180 --seeds 3 --parallel 48
for block in "s3:3:3" "s6:6:2" "s8:8:2"; do
  IFS=: read tag first n <<< "$block"
  for q in a b c d; do
    run_six run_travelplanner.py travelplanner-$tag$q --tasks-file harness/benchmarks/travelplanner/tasks_s3_$q.json --n-tasks 45 \
      --seed-start $first --seeds $n --parallel 48
  done
done
stop_servers
echo TRAVELPLANNER_DONE
