#!/bin/bash
# The SuperGPQA family: the 700-question stratified sample of
# harness/benchmarks/question_answering/supergpqa.py in three parts (supergpqa-a, -b, -c:
# questions 0 to 233, 234 to 466 and 467 to 699), ten seeds over four seed blocks (README,
# Section 4.8), six scenarios, 60 rounds, one GPU with both models. Needs
# data/supergpqa/supergpqa_700.jsonl (harness/tools/fetch_qa_data.py supergpqa). It
# changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/supergpqa}
export MAXLEN=16384 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
source $LOOP_ROOT/scripts/text_common.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
run_qa supergpqa supergpqa "0:234 234:233 467:233"
stop_servers
echo SUPERGPQA_DONE
