#!/bin/bash
# The cart-pole family (cartpole): ten scenarios, 20 seeds, one GPU with both
# models. The eight scenarios of the first block ran 200 rounds, of which the paper uses
# the first 100; the two 4B simulated-evaluator scenarios ran 100 rounds. The plants are
# simulated in harness/benchmarks/control/plant.py and need no data. It changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/cartpole}
export MAXLEN=16384 MAX_SEQS=128
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
C="--task cartpole --family cartpole --seeds 20 --rounds 200 --parallel 20 --resume"
PORT9B=http://127.0.0.1:8000; PORT4B=http://127.0.0.1:8100
python harness/runners/run_control.py $C --condition none-9b --generator qwen3.5:9b --mechanism none --server $PORT9B --eval-server $PORT9B > $LOGDIR/none-9b.log 2>&1 &
python harness/runners/run_control.py $C --condition none-4b --generator qwen3.5:4b --mechanism none --server $PORT4B --eval-server $PORT4B > $LOGDIR/none-4b.log 2>&1 &
python harness/runners/run_control.py $C --condition simgate-full-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion full --server $PORT9B --eval-server $PORT9B > $LOGDIR/simgate-full-9b.log 2>&1 &
python harness/runners/run_control.py $C --condition simgate-narrow-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion narrow --server $PORT9B --eval-server $PORT9B > $LOGDIR/simgate-narrow-9b.log 2>&1 &
python harness/runners/run_control.py $C --condition gate-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate --evidence response --server $PORT9B --eval-server $PORT9B > $LOGDIR/gate-9b-9b.log 2>&1 &
python harness/runners/run_control.py $C --condition gate-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism gate --evidence response --server $PORT9B --eval-server $PORT4B > $LOGDIR/gate-9b-4b.log 2>&1 &
python harness/runners/run_control.py $C --condition inspector-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism inspector --evidence response --max-factor 2 --server $PORT9B --eval-server $PORT9B > $LOGDIR/inspector-9b-9b.log 2>&1 &
python harness/runners/run_control.py $C --condition inspector-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism inspector --evidence response --max-factor 2 --server $PORT9B --eval-server $PORT4B > $LOGDIR/inspector-9b-4b.log 2>&1 &
wait
COMMON="--task cartpole --family cartpole --generator qwen3.5:4b --mechanism simgate --seeds 20 --rounds 100 --server http://127.0.0.1:8100 --parallel 20 --resume"
python harness/runners/run_control.py $COMMON --condition simgate-full-4b --sim-criterion full > $LOGDIR/simgate-full-4b.log 2>&1 &
python harness/runners/run_control.py $COMMON --condition simgate-narrow-4b --sim-criterion narrow > $LOGDIR/simgate-narrow-4b.log 2>&1 &
wait
stop_servers
echo CARTPOLE_DONE
