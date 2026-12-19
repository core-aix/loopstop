#!/bin/bash
# Sentence embeddings of every artifact of every family folder, for the embedding
# comparison (analysis/results_embed.py): a text as itself (a worked solution
# with its answer, a TravelPlanner plan rendered as data.py renders it for the sketch),
# a grid as its rows of digits, and a controller's parameter vector as its entries
# rendered as text. One GPU, under an hour per family folder. It changes
# to $LOOP_ROOT, reads the rows under $LOOP_ROWS (default results/loops/) and writes
# $LOOP_EMBEDDINGS/<family folder>/<scenario>.npz (default results/embeddings/).
export LOGDIR=${LOGDIR:-$LOOP_ROOT/results/logs/embed}
source $LOOP_ROOT/scripts/serve.sh
cd $ROOT
ROWS=${LOOP_ROWS:-results/loops}; EMB=${LOOP_EMBEDDINGS:-results/embeddings}
echo "embedding the rows under $ROWS into $EMB"
M="--model ${EMBED_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
embed() {   # embed FIELD FOLDER...   (FIELD "" takes the default: a grid for ARC-AGI, else code)
  local field=$1; shift
  for fam in "$@"; do
    [ -d $ROWS/$fam ] && python harness/tools/embed_artifacts.py $ROWS/$fam $EMB/$fam $M ${field:+--field $field}
  done
}
embed "" arc-agi arc-agi-b bigcodebench-hard bigcodebench-hard-s05 bigcodebench-hard-s10 \
  bigcodebench-hard-s15 mlagentbench-kaggle-tabular mlagentbench-kaggle-images
embed k_after cruise-control cartpole ship-heading two-mass-spring
embed plan $(cd $ROWS && ls -d travelplanner* 2>/dev/null)
embed math $(cd $ROWS && ls -d gpqa-diamond-* supergpqa-* scibench-* theoremqa-* 2>/dev/null)
echo EMBED_DONE
