# Third-party notices

The code of this repository is released under the Apache License 2.0 (`LICENSE`). A few
files hold material from other projects, which keeps its own license, listed here. The
benchmark data are not part of the repository: each user fetches them from their sources and
must follow the terms listed at the end.

## Material included in this repository

### MLAgentBench (MIT License)

MLAgentBench by Qian Huang, Jian Vora, Percy Liang and Jure Leskovec,
https://github.com/snap-stanford/MLAgentBench, commit
`5d71205cc20a8e95d43aa7cb7120e89ca3323e31`.

- `harness/benchmarks/mlagentbench/task_files/<task>/research_problem.txt` and
  `bench_research_problem.txt`: the benchmark's task statements, as published.
- `harness/benchmarks/mlagentbench/task_files/<task>/starter.py`: the benchmark's starter
  scripts (`<task>/env/train.py` upstream), as published for house-price, feedback and
  parkinsons-disease, and adapted for spaceship-titanic, fathomnet and identify-contrails
  (each of those three carries a header that says so).
- The editable sections in `harness/benchmarks/mlagentbench/slim.py` are taken from the same
  starter scripts.

The license text is in `harness/benchmarks/mlagentbench/task_files/LICENSE-MLAgentBench`. The
data descriptions of the six tasks describe the Kaggle competitions' data and are not
included; `harness/tools/fetch_mlagentbench_files.sh` fetches them from the same commit into
`data/mlagentbench/<task>/`.

### FathomNet fgvc-comp-2023 (MIT License)

`harness/tools/fathomnet_download_images.py` is modified from `download_images.py` in
https://github.com/fathomnet/fgvc-comp-2023 (author Eric Orenstein, MBARI).

```
MIT License

Copyright (c) 2023 FathomNet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### TravelPlanner (MIT License for the code, CC BY 4.0 for the data)

The planner instruction and the example plan in `harness/benchmarks/travelplanner/roles.py` are
adapted from `agents/prompts.py` of https://github.com/OSU-NLP-Group/TravelPlanner. The
checker in `harness/benchmarks/travelplanner/checker.py` calls the benchmark's evaluation
code from the user's clone (Section 4.7 of the README), and
`harness/benchmarks/travelplanner/tasks_s3_{a,b,c,d}.json` split the 180 validation queries of
the benchmark's dataset (https://huggingface.co/datasets/osunlp/TravelPlanner, CC BY 4.0) into
four quarters.

```
MIT License

Copyright (c) 2024 OSU Natural Language Processing

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Task id lists

- `harness/benchmarks/arc_agi/tasks_all.json` lists the ids of the 400 public evaluation tasks
  of ARC-AGI-1 (https://github.com/fchollet/ARC-AGI, Apache License 2.0).
- `harness/benchmarks/bigcodebench/tasks_bcb_hard_112.json` lists task ids of BigCodeBench-Hard
  (https://github.com/bigcode-project/bigcodebench, Apache License 2.0).

## Benchmarks fetched by the user (not included)

These are downloaded by the steps of the README. Each user accepts and follows the terms of
each source.

| benchmark | source | terms |
|---|---|---|
| ARC-AGI-1 | https://github.com/fchollet/ARC-AGI | Apache License 2.0 |
| BigCodeBench | https://github.com/bigcode-project/bigcodebench, `bigcode/bigcodebench-hard` on the Hugging Face hub | Apache License 2.0 |
| TravelPlanner | https://github.com/OSU-NLP-Group/TravelPlanner, `osunlp/TravelPlanner` on the hub | code MIT License, data CC BY 4.0 |
| GPQA | `Idavidrein/gpqa` on the hub (gated) | CC BY 4.0; its terms ask users not to reveal examples online |
| SuperGPQA | `m-a-p/SuperGPQA` on the hub | ODC-BY |
| SciBench | `xw27/scibench` on the hub | MIT License |
| TheoremQA | `TIGER-Lab/TheoremQA` on the hub | MIT License |

The six MLAgentBench-Kaggle tasks use the data of six Kaggle competitions, which each user
downloads from Kaggle after accepting that competition's rules. The rules restrict their use:

| task | competition | use allowed by the rules |
|---|---|---|
| house-price | House Prices: Advanced Regression Techniques | non-commercial use only |
| spaceship-titanic | Spaceship Titanic | any purpose, under CC BY 4.0 |
| feedback | Feedback Prize: English Language Learning | competition use only |
| parkinsons-disease | AMP Parkinson's Disease Progression Prediction | non-commercial use only, and under the AMP-PD data use agreement |
| fathomnet | FathomNet 2023 (fathomnet-out-of-sample-detection) | non-commercial use only; the images are CC BY-NC-ND 4.0 and the annotations CC BY-ND 4.0 |
| identify-contrails | Google Research: Identify Contrails to Reduce Global Warming | any purpose, under CC BY 4.0 |

The FathomNet images and annotations are provided by FathomNet and the Monterey Bay Aquarium
Research Institute (MBARI), whose contribution we acknowledge.
