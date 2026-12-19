#!/bin/bash
# The data descriptions of the six MLAgentBench-Kaggle tasks, which describe the Kaggle
# competitions' data and are not redistributed here. They are fetched from MLAgentBench
# (https://github.com/snap-stanford/MLAgentBench) at the commit the loops ran with and saved
# under data/mlagentbench/<task>/, where harness/benchmarks/mlagentbench/tasks.py reads them.
# It changes to the root of this repository.
set -e
cd "$(dirname "$0")/../.."
COMMIT=5d71205cc20a8e95d43aa7cb7120e89ca3323e31
BASE=https://raw.githubusercontent.com/snap-stanford/MLAgentBench/$COMMIT/MLAgentBench/benchmarks
# task here, task folder upstream, file upstream, file name here
while read -r task upstream file name; do
  dest=data/mlagentbench/$task/$name
  mkdir -p "$(dirname "$dest")"
  curl -sSfL -o "$dest.part" "$BASE/$upstream/env/$file"
  mv "$dest.part" "$dest"
  echo "wrote $(pwd)/$dest"
done <<'EOF'
house-price house-price data_description.txt data_description.txt
spaceship-titanic spaceship-titanic task_descriptor.txt task_descriptor.txt
feedback feedback data_description.txt bench_data_description.txt
parkinsons-disease amp-parkinsons-disease-progression-prediction data_description.txt bench_data_description.txt
fathomnet fathomnet data_description.txt bench_data_description.txt
identify-contrails identify-contrails data_description.txt bench_data_description.txt
EOF
echo MLAGENTBENCH_FILES_DONE
