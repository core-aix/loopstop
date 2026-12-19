#!/bin/bash
# The SciBench family: the 580 textbook problems of
# harness/benchmarks/question_answering/scibench.py in three parts (scibench-a, -b, -c:
# problems 0 to 193, 194 to 386 and 387 to 579), ten seeds over four seed blocks (README,
# Section 4.8), six scenarios, 60 rounds, one GPU with both models. Needs
# data/scibench/scibench_all.jsonl (harness/tools/fetch_qa_data.py scibench). It changes
# to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/scibench}
export MAXLEN=16384 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
source $LOOP_ROOT/scripts/text_common.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
run_qa scibench scibench "0:194 194:193 387:193"
stop_servers
echo SCIBENCH_DONE
