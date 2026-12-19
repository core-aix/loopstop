#!/bin/bash
# The cost table: the sketch update, the rule's own computation per round and the embedding
# of the same artifacts timed on one CPU thread and on one GPU, and the loop's own round
# from the summaries, for every family. One GPU, minutes. tables.py turns
# results/analysis/cost.json into the cost table of the paper (the mean over the families);
# table_cost.py prints the values per family. It changes to $LOOP_ROOT/analysis.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/cost}
source $LOOP_ROOT/scripts/serve.sh
export LOOP_ROWS=${LOOP_ROWS:-$LOOP_ROOT/results/loops}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd $ROOT/analysis
python results_cost.py && python table_cost.py
echo COST_DONE
