#!/bin/bash
# The two image tasks of MLAgentBench-Kaggle on the GPU workstation: Claude Haiku 4.5
# through the CLI in every role (the alias is pinned to claude-haiku-4-5-20251001 in
# harness/models/claude_cli.py), the bounded-section artifact, four scenarios, ten seeds, sixty
# rounds, with the rejected-proposal block in the generator's message, the scripts trained
# by the venv's interpreter on the GPUs named in GPUS (three loops per scenario in flight;
# GPUS=0,0,1 puts two thirds of the scripts on GPU 0, GPUS=1,1,1 all of them on GPU 1).
# Start it detached:  setsid nohup bash scripts/mlagentbench_images.sh > launch.log 2>&1 < /dev/null &
# MLAB_WORK is a scratch folder on the workstation (the CLI's working folder) and MLAB_PY the
# interpreter of a venv with torch, pandas and scikit-learn. The logs go to
# results/logs/mlagentbench-kaggle-images/ and the rows to
# results/loops/mlagentbench-kaggle-images/.
cd "$(dirname "$0")/.."
export PATH=$HOME/.local/bin:$PATH
MLAB_WORK=${MLAB_WORK:-/tmp/mlab}
LOGS=${LOGS:-results/logs/mlagentbench-kaggle-images}; mkdir -p "$LOGS"
echo "logs go to $(cd "$LOGS" && pwd); the rows go to ${LOOP_ROWS:-$(pwd)/results/loops}/mlagentbench-kaggle-images/"
export CLAUDE_WORKDIR=${CLAUDE_WORKDIR:-$MLAB_WORK/claude-role} CLAUDE_BUDGET_USD=${CLAUDE_BUDGET_USD:-320} CLAUDE_EFFORT=low MAX_THINKING_TOKENS=1024
mkdir -p "$CLAUDE_WORKDIR"
PY=${MLAB_PY:-python3}
COMMON="--family mlagentbench-kaggle-images --task ${TASK:-images} --seeds ${SEEDS:-10} --rounds 60 --parallel ${PARALLEL:-3} --gpus ${GPUS:-0,0,1} --python $PY --skip-canary --server claude --resume"
$PY harness/runners/run_mlagentbench.py $COMMON --condition none-haiku --generator haiku --mechanism none > "$LOGS/none-haiku.log" 2>&1 &
$PY harness/runners/run_mlagentbench.py $COMMON --condition valgate-haiku --generator haiku --mechanism valgate > "$LOGS/valgate-haiku.log" 2>&1 &
$PY harness/runners/run_mlagentbench.py $COMMON --condition gate-haiku-haiku --generator haiku --evaluator haiku --mechanism gate --eval-server claude > "$LOGS/gate-haiku-haiku.log" 2>&1 &
$PY harness/runners/run_mlagentbench.py $COMMON --condition inspector-haiku-haiku --generator haiku --evaluator haiku --mechanism inspector --eval-server claude > "$LOGS/inspector-haiku-haiku.log" 2>&1 &
wait
echo MLAB_WS_DONE
