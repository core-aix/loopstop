#!/bin/bash
# TravelPlanner (Xie et al., 2024) for harness/benchmarks/travelplanner/checker.py: the
# benchmark's public repository (OSU-NLP-Group/TravelPlanner on GitHub; set
# TRAVELPLANNER_REPO to its clone URL) at the commit the loops ran with (its evaluation
# code is the checker), its query files from the Hugging Face hub (osunlp/TravelPlanner)
# under data/, and its database, which the benchmark distributes as a zip linked from its
# README (unzip it into the repository's root, so that database/ sits beside evaluation/).
# It changes to the root of this repository and clones into data/TravelPlanner.
set -e
cd "$(dirname "$0")/../.."
TP=data/TravelPlanner
mkdir -p data
if [ ! -d $TP/.git ]; then
  git clone ${TRAVELPLANNER_REPO:?set TRAVELPLANNER_REPO to the clone URL of OSU-NLP-Group/TravelPlanner} $TP
fi
git -C $TP checkout e52c87f4ac348a3410c46dc3553c519db5ec5e23
echo "TravelPlanner cloned into $(pwd)/$TP"
mkdir -p $TP/data
python - <<'EOF'
import os
import shutil
from huggingface_hub import hf_hub_download
for name in ("train.csv", "validation.csv"):
    shutil.copyfile(hf_hub_download("osunlp/TravelPlanner", name, repo_type="dataset"),
                    f"data/TravelPlanner/data/{name}")
    print("wrote", os.path.abspath(f"data/TravelPlanner/data/{name}"))
EOF
if [ ! -d $TP/database/flights ]; then
  echo "Download the database zip linked from $TP/README.md (step 2 of its setup) and unzip"
  echo "it into $TP, then run: python -m harness.benchmarks.travelplanner.checker --canary"
else
  python -m harness.benchmarks.travelplanner.checker --canary
fi
