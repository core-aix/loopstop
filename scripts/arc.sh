#!/bin/bash
# The ARC-AGI family (arc-agi and arc-agi-b): six scenarios over all 400 evaluation tasks
# (harness/benchmarks/arc_agi/tasks_all.json), 20 seeds, 60 rounds, one GPU with both
# models. Clone ARC-AGI-1 into data/ARC-AGI first (README, Section 4.3). The whole family is on the
# order of 200 GPU-hours; --resume continues every loop from its last row, so the script
# can be stopped and restarted, and the six scenarios can run as separate invocations of
# one scenario each (comment the others out), each on its own GPU. Two invocations must
# never append to the same rows file: give each its own --family name if they run
# at once, and list every family folder in analysis/data.py's ARC. The
# paper's rows came from two such invocations per scenario, arc-agi (the first 120
# tasks and the first half of the remaining 280) and arc-agi-b (the second half),
# which the loader unions; this script runs the whole task list into arc-agi. It changes
# to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/arc}
export MAXLEN=32768 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
A="--family arc-agi --tasks-file harness/benchmarks/arc_agi/tasks_all.json --seeds 20 --rounds 60 --parallel 96 --resume"
PORT9B=http://127.0.0.1:8000; PORT4B=http://127.0.0.1:8100
python harness/runners/run_arc_agi.py $A --condition none-9b --generator qwen3.5:9b --mechanism none --server $PORT9B --eval-server $PORT9B > $LOGDIR/none-9b.log 2>&1 &
python harness/runners/run_arc_agi.py $A --condition gate-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate --server $PORT9B --eval-server $PORT9B > $LOGDIR/gate-9b-9b.log 2>&1 &
python harness/runners/run_arc_agi.py $A --condition inspector-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism inspector --server $PORT9B --eval-server $PORT9B > $LOGDIR/inspector-9b-9b.log 2>&1 &
python harness/runners/run_arc_agi.py $A --condition none-4b --generator qwen3.5:4b --mechanism none --server $PORT4B --eval-server $PORT4B > $LOGDIR/none-4b.log 2>&1 &
python harness/runners/run_arc_agi.py $A --condition gate-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism gate --server $PORT9B --eval-server $PORT4B > $LOGDIR/gate-9b-4b.log 2>&1 &
python harness/runners/run_arc_agi.py $A --condition inspector-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism inspector --server $PORT9B --eval-server $PORT4B > $LOGDIR/inspector-9b-4b.log 2>&1 &
wait
stop_servers
echo ARC_DONE
