#!/bin/bash
# The four tabular tasks of MLAgentBench-Kaggle (house-price, spaceship-titanic, feedback,
# parkinsons-disease): Claude Haiku 4.5 through the CLI in every role (the alias is pinned
# to claude-haiku-4-5-20251001 in harness/models/claude_cli.py), the bounded-section
# artifact, four scenarios, ten seeds, sixty rounds, into results/loops/mlagentbench-kaggle-tabular.
# Run where the `claude` command-line interface is logged in; the sandbox runs scikit-learn
# locally on the CPU. The tabular tasks ran without the rejected-proposal block in the
# generator's message (--no-rejected-feedback), which this launcher passes. It changes to
# the root of the repository.
cd "$(dirname "$0")/.."
LOGS=${LOGS:-results/logs/mlagentbench-kaggle-tabular}; mkdir -p "$LOGS"
echo "logs go to $(cd "$LOGS" && pwd); the rows go to ${LOOP_ROWS:-$(pwd)/results/loops}/mlagentbench-kaggle-tabular/"
export CLAUDE_WORKDIR=${CLAUDE_WORKDIR:-/tmp/claude-role} CLAUDE_BUDGET_USD=${CLAUDE_BUDGET_USD:-150} CLAUDE_EFFORT=low MAX_THINKING_TOKENS=1024 LOKY_MAX_CPU_COUNT=1
# SEEDS and PARALLEL can be changed; --resume skips the loops already complete on disk
COMMON="--family mlagentbench-kaggle-tabular --task ${TASK:-tabular} --seeds ${SEEDS:-10} --rounds 60 --parallel ${PARALLEL:-6} --skip-canary --server claude --resume --no-rejected-feedback"
python3 harness/runners/run_mlagentbench.py $COMMON --condition none-haiku --generator haiku --mechanism none > "$LOGS/none-haiku.log" 2>&1 &
python3 harness/runners/run_mlagentbench.py $COMMON --condition valgate-haiku --generator haiku --mechanism valgate > "$LOGS/valgate-haiku.log" 2>&1 &
python3 harness/runners/run_mlagentbench.py $COMMON --condition gate-haiku-haiku --generator haiku --evaluator haiku --mechanism gate --eval-server claude > "$LOGS/gate-haiku-haiku.log" 2>&1 &
python3 harness/runners/run_mlagentbench.py $COMMON --condition inspector-haiku-haiku --generator haiku --evaluator haiku --mechanism inspector --eval-server claude > "$LOGS/inspector-haiku-haiku.log" 2>&1 &
wait
