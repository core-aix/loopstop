#!/bin/bash
# Shared shell of the five text families (TravelPlanner and the four question-answering
# benchmarks). Source it after serve.sh. run_six RUNNER FOLDER ARGS... runs the six
# scenarios of a text family into results/loops/FOLDER/<scenario>, every scenario as one runner
# process, and waits for all six: no evaluator with the 9B and with the 4B generator, and
# the model evaluator and the inspector with the 9B generator under a 9B and a 4B
# evaluator. The servers are those of start_both_models (9B on 8000, 4B on 8100).
run_six() {
  local runner=$1 folder=$2; shift 2
  local S9=http://127.0.0.1:8000 S4=http://127.0.0.1:8100
  local C="--family $folder --rounds 60 --resume --skip-canary $*"
  mkdir -p $LOGDIR/$folder
  python harness/runners/$runner $C --condition none-9b --generator qwen3.5:9b --mechanism none --server $S9 > $LOGDIR/$folder/none-9b.log 2>&1 &
  python harness/runners/$runner $C --condition none-4b --generator qwen3.5:4b --mechanism none --server $S4 > $LOGDIR/$folder/none-4b.log 2>&1 &
  python harness/runners/$runner $C --condition gate-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate --server $S9 --eval-server $S9 > $LOGDIR/$folder/gate-9b-9b.log 2>&1 &
  python harness/runners/$runner $C --condition gate-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism gate --server $S9 --eval-server $S4 > $LOGDIR/$folder/gate-9b-4b.log 2>&1 &
  python harness/runners/$runner $C --condition inspector-9b-9b --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism inspector --server $S9 --eval-server $S9 > $LOGDIR/$folder/inspector-9b-9b.log 2>&1 &
  python harness/runners/$runner $C --condition inspector-9b-4b --generator qwen3.5:9b --evaluator qwen3.5:4b --mechanism inspector --server $S9 --eval-server $S4 > $LOGDIR/$folder/inspector-9b-4b.log 2>&1 &
  wait
  echo "$folder done"
}

# run_qa DATASET FAMILY "START:N ..." runs a question-answering family as the paper's rows
# were produced: the question list split by index into parts a, b, c, ... (one folder per
# part, so that one runner owns each rows file), seeds 0 to 2 into FAMILY-<part>, seeds 3
# to 5 into FAMILY-s3<part>, seeds 6 and 7 into FAMILY-s6<part>, and seeds 8 and 9 into
# FAMILY-s8<part>. The folders run one after another on the one GPU; on several GPUs the
# folders can run at once, one invocation per folder. The scorer's canary runs first.
run_qa() {
  local dataset=$1 family=$2 parts=$3 letters=abcdefgh i=0
  python -c "import sys; from harness.runners.run_question_answering import canary; sys.exit(canary('$dataset'))" \
    || { echo SCORER_CANARY_FAILED; return 1; }
  for block in ":0:3" "s3:3:3" "s6:6:2" "s8:8:2"; do
    IFS=: read tag first n <<< "$block"
    i=0
    for part in $parts; do
      IFS=: read start count <<< "$part"
      run_six run_question_answering.py $family-$tag${letters:$i:1} --dataset $dataset --start $start \
        --n-tasks $count --seed-start $first --seeds $n --parallel ${PAR:-40}
      i=$((i + 1))
    done
  done
}
