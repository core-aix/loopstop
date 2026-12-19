#!/bin/bash
# The data of the two image tasks of MLAgentBench-Kaggle, fetched on a machine with a
# Kaggle token (~/.kaggle/kaggle.json) whose owner accepted both competitions' rules.
# Everything lands under $DATA (default: data/mlagentbench of this repository), so that
# data/mlagentbench/fathomnet holds train.csv, category_key.csv and images/.
#   fathomnet: the competition's zip (csv and COCO json), then the training images from
#     FathomNet's public URLs through the benchmark's own download_images.py
#   identify-contrails: see convert_contrails.py (the public TFRecords) or fetch_contrails.py
#     (a subset of records, file by file through the Kaggle API)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA=${DATA:-$HERE/../../data/mlagentbench}; PY=${PY:-python3}
mkdir -p $DATA/fathomnet && cd $DATA/fathomnet
if [ ! -f multilabel_classification/train.csv ]; then
  $PY -m kaggle competitions download -c fathomnet-out-of-sample-detection -p .
  unzip -n -q fathomnet-out-of-sample-detection.zip && rm -f fathomnet-out-of-sample-detection.zip
fi
cp multilabel_classification/train.csv train.csv
$PY -m pip install -q requests progressbar2
$PY $HERE/fathomnet_download_images.py object_detection/train.json --outpath images
echo "fathomnet data under $(pwd): $(ls images | wc -l) images"
echo FATHOMNET_DONE
