#!/bin/bash
# The BigCodeBench-Hard family: six scenarios over the 112 tasks of
# harness/benchmarks/bigcodebench/tasks_bcb_hard_112.json, 20 seeds, 60 rounds, one GPU with both models, about a day
# per five seeds. Seeds 0 to 4 go to bigcodebench-hard and seeds 5 to 9, 10 to 14 and 15 to
# 19 to bigcodebench-hard-s05, -s10 and -s15 (one runner per rows file; the four blocks can
# run at once on four GPUs, one invocation per block). Run harness/tools/check_runner.py
# first (README, Section 4.4). --resume continues every loop from its last row. It changes
# to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/bigcodebench-hard}
export MAXLEN=16384 MAX_SEQS=128
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
PORT9B=http://127.0.0.1:8000; PORT4B=http://127.0.0.1:8100
for block in "bigcodebench-hard:0" "bigcodebench-hard-s05:5" "bigcodebench-hard-s10:10" "bigcodebench-hard-s15:15"; do
  IFS=: read folder first <<< "$block"
  mkdir -p $LOGDIR/$folder
  B="--family $folder --benchmark bcb-hard --tasks-file harness/benchmarks/bigcodebench/tasks_bcb_hard_112.json --seed-start $first --seeds 5 --rounds 60 --feedback public --public-share 0.4 --gate-threshold strict --cap-usd 0 --resume"
  python harness/runners/run_bigcodebench.py $B --condition none-9b --generator qwen3.5:9b --mechanism none --server $PORT9B --eval-server $PORT9B --parallel 8 > $LOGDIR/$folder/none-9b.log 2>&1 &
  python harness/runners/run_bigcodebench.py $B --condition testgate-9b --generator qwen3.5:9b --mechanism testgate --server $PORT9B --eval-server $PORT9B --parallel 16 > $LOGDIR/$folder/testgate-9b.log 2>&1 &
  python harness/runners/run_bigcodebench.py $B --condition gate-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate --server $PORT9B --eval-server $PORT9B --parallel 8 > $LOGDIR/$folder/gate-9b-9b.log 2>&1 &
  python harness/runners/run_bigcodebench.py $B --condition inspector-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism inspector --server $PORT9B --eval-server $PORT9B --parallel 8 > $LOGDIR/$folder/inspector-9b-9b.log 2>&1 &
  python harness/runners/run_bigcodebench.py $B --condition none-4b --generator qwen3.5:4b --mechanism none --server $PORT4B --eval-server $PORT4B --parallel 8 > $LOGDIR/$folder/none-4b.log 2>&1 &
  python harness/runners/run_bigcodebench.py $B --condition testgate-4b --generator qwen3.5:4b --mechanism testgate --server $PORT4B --eval-server $PORT4B --parallel 16 > $LOGDIR/$folder/testgate-4b.log 2>&1 &
  wait
done
stop_servers
echo BIGCODEBENCH_HARD_DONE
