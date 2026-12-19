#!/bin/bash
# The GPQA Diamond family: 198 questions in two parts (gpqa-diamond-a, questions 0 to 98,
# and gpqa-diamond-b, 99 to 197), ten seeds over four seed blocks (README, Section 4.8),
# six scenarios, 60 rounds, one GPU with both models. Needs data/gpqa/gpqa_diamond.csv
# (harness/tools/fetch_qa_data.py gpqa). It changes to $LOOP_ROOT.
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/gpqa-diamond}
export MAXLEN=16384 MAX_SEQS=256
source $LOOP_ROOT/scripts/serve.sh
source $LOOP_ROOT/scripts/text_common.sh
cd $ROOT
gpu_monitor
start_both_models || { stop_servers; exit 1; }
run_qa gpqa gpqa-diamond "0:99 99:99"
stop_servers
echo GPQA_DIAMOND_DONE
