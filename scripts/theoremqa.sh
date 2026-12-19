#!/bin/bash
# The TheoremQA family: the 688 kept questions of
# harness/benchmarks/question_answering/theoremqa.py in three parts (theoremqa-a, -b, -c:
# questions 0 to 229, 230 to 458 and 459 to 687), ten seeds over four seed blocks (README,
# Section 4.8), six scenarios, 60 rounds, one GPU with both models. Needs
# data/theoremqa/theoremqa_all.jsonl (harness/tools/fetch_qa_data.py theoremqa). It
# changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/theoremqa}
export MAXLEN=16384 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
source $LOOP_ROOT/scripts/text_common.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
run_qa theoremqa theoremqa "0:230 230:229 459:229"
stop_servers
echo THEOREMQA_DONE
