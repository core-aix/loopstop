#!/bin/bash
# The cruise-control family (cruise-control): ten scenarios, 20 seeds. The six scenarios
# without a model evaluator ran against an Ollama server (OLLAMA_HOST) for 300 rounds, of
# which the paper uses the first 100; the four with a model evaluator or an inspector ran
# against vLLM for 100 rounds, one GPU with both models. It changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/cruise-control}
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
OLLAMA=${OLLAMA_HOST:?set OLLAMA_HOST to the host serving qwen3.5:4b and qwen3.5:9b through Ollama}
O="--task hill --family cruise-control --seeds 20 --rounds 300 --server http://$OLLAMA:11434 --parallel 8 --resume"
python harness/runners/run_control.py $O --condition none-4b --generator qwen3.5:4b --mechanism none > $LOGDIR/none-4b.log 2>&1 &
python harness/runners/run_control.py $O --condition none-9b --generator qwen3.5:9b --mechanism none > $LOGDIR/none-9b.log 2>&1 &
python harness/runners/run_control.py $O --condition simgate-comfort-4b --generator qwen3.5:4b --mechanism simgate --sim-criterion comfort > $LOGDIR/simgate-comfort-4b.log 2>&1 &
python harness/runners/run_control.py $O --condition simgate-comfort-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion comfort > $LOGDIR/simgate-comfort-9b.log 2>&1 &
python harness/runners/run_control.py $O --condition simgate-speed-4b --generator qwen3.5:4b --mechanism simgate --sim-criterion speed > $LOGDIR/simgate-speed-4b.log 2>&1 &
python harness/runners/run_control.py $O --condition simgate-speed-9b --generator qwen3.5:9b --mechanism simgate --sim-criterion speed > $LOGDIR/simgate-speed-9b.log 2>&1 &
wait
export MAXLEN=16384 MAX_SEQS=128
gpu_monitor
start_both_models || { stop_servers; exit 1; }
V="--task hill --family cruise-control --generator qwen3.5:9b --evidence response --seeds 20 --rounds 100 --server http://127.0.0.1:8000 --parallel 20 --resume"
python harness/runners/run_control.py $V --condition gate-9b-4b --evaluator qwen3.5:4b --mechanism gate --eval-server http://127.0.0.1:8100 > $LOGDIR/gate-9b-4b.log 2>&1 &
python harness/runners/run_control.py $V --condition gate-9b-9b --evaluator qwen3.5:9b --mechanism gate --eval-server http://127.0.0.1:8000 > $LOGDIR/gate-9b-9b.log 2>&1 &
python harness/runners/run_control.py $V --condition inspector-9b-4b --evaluator qwen3.5:4b --mechanism inspector --max-factor 2 --bounded-inspector --eval-server http://127.0.0.1:8100 > $LOGDIR/inspector-9b-4b.log 2>&1 &
python harness/runners/run_control.py $V --condition inspector-9b-9b --evaluator qwen3.5:9b --mechanism inspector --max-factor 2 --bounded-inspector --eval-server http://127.0.0.1:8000 > $LOGDIR/inspector-9b-9b.log 2>&1 &
wait
stop_servers
echo CRUISE_CONTROL_DONE
