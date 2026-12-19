# LoopStop: Quality-Blind Detection of Settling in Agentic AI Loops

Code for the paper **Quality-Blind Detection of Settling in Agentic AI Loops** by Shiqiang
Wang (University of Exeter) and Herbert Woisetschläger (IBM Research), published at the
International Conference on Learning Representations (ICLR) 2027.

```bibtex
@inproceedings{wang2027loopstop,
  title={Quality-Blind Detection of Settling in Agentic AI Loops},
  author={Wang, Shiqiang and Woisetschl{\"a}ger, Herbert},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

The code is released under the Apache License 2.0 (see `LICENSE`). A few files hold
material from MLAgentBench, the FathomNet challenge and TravelPlanner under their MIT
licenses, and the benchmarks that the loops read are fetched by the user under their own
terms, some of which restrict use to non-commercial purposes; `THIRD_PARTY_NOTICES.md`
lists both.

This repository holds everything behind the paper: the LoopStop algorithm and the sketch,
the baselines it is compared with, the harness that ran the twelve families of loops, the
run scripts that produced the recorded rounds, and the analysis scripts that turn those
rounds into every table and figure. It holds no collected data, so the tables and figures
cannot be produced before the loops have been run and their rows are on disk.

The twelve families, in the order of every table and figure of the paper: cart-pole,
cruise control, ship heading, two-mass spring (the four controller families), ARC-AGI,
BigCodeBench-Hard, MLAgentBench-Kaggle, TravelPlanner, GPQA Diamond, SuperGPQA, SciBench
and TheoremQA.

The method itself is the package `loopstop/`, which needs numpy alone and nothing else in
this repository: `sketch.path` turns the artifacts of a loop into its path of sketches, and
`detect.adapt_stop` returns the round at which LoopStop stops the loop (`smoke_test.py`
shows both calls on synthetic loops).

## Reproduction, step by step

Run the steps in this order. Each one depends on the ones before it. Every command below
runs from the root of the repository unless it says otherwise.

1. **Environment** (Section 2): create the two Python environments, one for the analysis
   and one for the loops with vLLM, and download the two Qwen3.5 models.
2. **Smoke test** (Section 3): `python3 smoke_test.py` checks the algorithm, the sketch
   and the baselines on synthetic input in seconds, with no data.
3. **Benchmark data** (Section 4, one subsection per family): fetch the ARC-AGI evaluation
   tasks, the BigCodeBench-Hard split, the six Kaggle task datasets, TravelPlanner and the
   four question-answering benchmarks into `data/`; the four controller families simulate
   their plants and need no download.
4. **Run the loops** (Section 4): one run script per family under `scripts/` writes the rows
   to `results/loops/<family folder>/<scenario>/`. This is the long step, hundreds of GPU-hours in
   total (ARC-AGI alone is about 200).
5. **Embeddings and cost timings** (Section 5): `scripts/embed.sh` and `scripts/cost.sh`, on one
   GPU, after the rows are in place. The embeddings go to `results/embeddings/`.
6. **Analysis chain** (Section 6): the scripts under `analysis/`, in the listed order, write
   the result files under `results/analysis/`, every table body under `results/tables/` and
   every figure under `results/figures/`.
7. **Mapping** (Section 7): which script produces which table and figure of the paper.

## 1. Layout

```
README.md, LICENSE          this file and the Apache License 2.0
THIRD_PARTY_NOTICES.md      the licenses of included third-party material and the terms of
                            the benchmarks fetched by the user
requirements.txt            the analysis environment (pinned)
requirements-harness.txt    the environment of the loops (pinned)
smoke_test.py               the sketch, LoopStop and the baselines on synthetic inputs, no data needed

loopstop/                   the method, importable on its own (numpy only)
  detect.py                 LoopStop (adapt_stop), its family-of-views form (adapt_family),
                            the coherence, the constants from the two settings
                            (settings_from), and every published rule it is compared with;
                            nothing here touches the quality
  sketch.py                 the parts of an artifact, the signed hashing, the update of a
                            round (update), and the path (path)
  example.py                the traced session of the appendix table (python -m loopstop.example)

harness/                    running the loops
  paths.py                  the folders the harness reads and writes (data/, results/loops/)
  core/                     the loop mechanics (mechanisms.py: none, gate, inspector), the
                            result folder and row schema (record.py), the per-bin curves of
                            a control run (curves.py)
  models/                   clients for vLLM (vllm_client.py) and Ollama (ollama.py), the
                            backend chooser (clients.py), the text client of the code loops
                            (local_text.py), and claude_cli.py (the Claude CLI)
  benchmarks/               one package per benchmark: its roles, task lists and the scorer
                            of the true quality, which no role sees
    control/                the four controller families: the plants (plant.py for cruise
                            control and cart-pole, ship.py, twomass.py) and the model roles
                            (llm_agents.py for cruise control, vector_agents.py for
                            cart-pole, and the roles in ship.py and twomass.py)
    arc_agi/                ARC-AGI roles (roles.py) and the list of all 400 evaluation
                            tasks (tasks_all.json)
    bigcodebench/           BigCodeBench-Hard roles (roles.py), the hidden-test oracle
                            (oracle.py), the 112 tasks of the family (tasks_bcb_hard_112.json),
                            and the scripts that select usable tasks (select_tasks.py,
                            screen_tasks.py)
    mlagentbench/           MLAgentBench-Kaggle roles, sandbox, tasks and scorers (tasks.py),
                            and the bounded-section form (slim.py); task_files/<task>/ holds
                            the benchmark's task statements and starter scripts (MIT, see
                            task_files/LICENSE-MLAgentBench)
    travelplanner/          TravelPlanner roles (roles.py), the benchmark's checker as the
                            quality (checker.py), and the four quarters of the 180 queries
                            (tasks_s3_{a,b,c,d}.json)
    question_answering/     the question-answering roles (roles.py) and one loader and scorer
                            per benchmark (gpqa.py, supergpqa.py, scibench.py, theoremqa.py),
                            each with the selection rule of its sample
  runners/                  one command-line runner per benchmark: run_control.py (cruise
                            control and cart-pole), run_ship_heading.py,
                            run_two_mass_spring.py, run_arc_agi.py, run_bigcodebench.py,
                            run_mlagentbench.py (the bounded section, the paper's form),
                            run_mlagentbench_whole.py (the whole script, whose helpers the
                            first imports), run_travelplanner.py, run_question_answering.py
  tools/                    check_runner.py (the sandbox check of BigCodeBench-Hard),
                            embed_artifacts.py, split_rows.py, and the data fetch scripts
                            (fetch_qa_data.py, fetch_travelplanner.sh, fetch_fathomnet.sh,
                            fetch_fathomnet_images.py, fathomnet_download_images.py,
                            convert_contrails.py, fetch_contrails.py,
                            fetch_mlagentbench_files.sh)

scripts/                    one run script per family: cartpole.sh, cruise_control.sh,
                            ship_heading.sh, two_mass_spring.sh, arc.sh,
                            bigcodebench_hard.sh, mlagentbench_tabular.sh,
                            mlagentbench_images.sh, travelplanner.sh, gpqa_diamond.sh,
                            supergpqa.sh, scibench.sh, theoremqa.sh; serve.sh (the vLLM
                            servers) and text_common.sh (the six scenarios of a text family),
                            which the run scripts source; embed.sh and cost.sh

analysis/                   the analysis chain (Section 6), run from this folder
  paths.py                  the folders the analysis reads and writes
  data.py                   loaders: one trajectory per loop from the rows on disk, the
                            folders of every family, and a cache per scenario under
                            results/cache/
  results.py                the rules and their grids (METHODS), the scoring, the parallel
                            map, and -> results/analysis/numbers.json (the supporting numbers)
  stopcache.py              the cache of every rule's stops, results/cache/stops/
  results_families.py       -> families.json and fixed.json (Table 1, the thresholds fixed
                            once, and most appendix tables)
  results_extra.py          -> extra.json (task success, the trade-off over every threshold,
                            rules capped at LoopStop's rounds, leave one family out)
  results_assumptions.py    -> assumptions.json (the checks of the assumptions)
  results_decline_phases.py -> decline_phases.json (the direction of the changes in four
                            windows around each loop's best round)
  results_continue.py       -> continue.json (LoopStop at several memories and delays, and
                            every loop continued after the stop)
  results_tradeoff_select.py -> tradeoff_select.json (the memory and delay chosen on the
                            other families under a cost per round or a limit on the rounds)
  results_newfam.py         -> newfam.json (two supplementary experiments, see Section 6)
  results_heldout.py        the scorer of a family on its own, which results_newfam.py imports
  results_allocation.py     -> allocation.json (where each rule stops, Figure 3)
  results_loopwise.py       -> loopwise.json (the threshold that suits each scenario)
  results_worst.py          -> worst.json (quality given up in the worst scenario)
  results_success.py        -> success.json (task success on ARC-AGI and BigCodeBench-Hard)
  results_embed.py          -> embed.json (the sentence-embedding comparison)
  results_cost.py           -> cost.json (cost per round, on a GPU machine)
  results_delay.py          -> delay.json (tables.py loads it)
  results_views.py          -> views.json (Algorithm 2 on four views of the cruise-control
                            loops, Table H.11)
  results_sketch_settings.py  the one-off sweep over the sketch's settings
  fig_quality.py            -> fig_quality.pdf (Figure 2)
  fig_conditions.py         -> fig_conditions_<family>.pdf (every scenario)
  fig_evidence.py           -> fig_evidence_<family>.pdf (where the evidence comes from)
  fig_sweep.py              -> fig_sweep.pdf (memory and delay)
  fig_tradeoff.py           -> fig_tradeoff_all.pdf (quality against rounds, every family)
  fig_allocation.py         -> fig_tradeoff.pdf (Figure 3) and fig_allocation_examples.pdf
  fig_assumptions.py        -> fig_meanratio.pdf and fig_stop_delay.pdf
  figures.py                -> fig_pipeline, fig_construction, fig_problem, fig_detector
  cropink.py                crops a figure PDF to its ink (needs pdftoppm and pdfcrop)
  tables.py                 prints every generated table body, or with --write saves each one
                            under results/tables/ (--apply rewrites a copy of the paper's
                            LaTeX source named by PAPER_TEX)
  tables_assumptions.py, tables_appendix.py, tables_newfam.py
                            table bodies that tables.py imports
  table_cost.py             prints the cost of every family from cost.json
  prewarm_probe.py          the pre-warm-up probe; part 6 gives the false-stop bound
```

The two folders that the programs write, `data/` and `results/`, are not part of the
repository. Each program creates the folder it writes to, prints where it saved its files,
and git ignores both folders.

### Where files are saved

| step | writes to | the console names |
|---|---|---|
| fetch scripts (Section 4) | `data/<benchmark>/`, e.g. `data/gpqa`, `data/TravelPlanner`, `data/mlagentbench/<task>` (ARC-AGI is cloned into `data/ARC-AGI` by hand) | every file or folder written |
| runners (Section 4) | `results/loops/<family folder>/<scenario>/` (`LOOP_ROWS` names another folder) | the scenario's folder, at the start of the run |
| run scripts under `scripts/` | logs in `results/logs/<family>/` (`LOGDIR`, or `LOGS` for the two MLAgentBench-Kaggle scripts) | the log folder and the rows folder |
| `select_tasks.py`, `screen_tasks.py` (Section 4.4) | `results/bigcodebench/` | the file written |
| `scripts/embed.sh` (Section 5) | `results/embeddings/<family folder>/<scenario>.npz` (`LOOP_EMBEDDINGS`) | every `.npz` file |
| analysis scripts (Section 6) | `results/analysis/<name>.json` | `wrote <path>` for every file |
| loader and stop caches | `results/cache/` and `results/cache/stops/` (`LOOP_CACHE`, `STOP_CACHE`) | the cache folder, when an entry is first written |
| figure scripts | `results/figures/<name>.pdf` (`figures.py` also a `.png`) | `wrote <path>` for every figure |
| `tables.py --write` | `results/tables/<label>.tex` | the folder and the files |

A path printed by a script is absolute. Deleting `results/` removes every output, and the
next run creates the folders again.

Excluded on purpose: the recorded rows of every family folder, the embeddings, the JSON
result files and caches, the figures, the logs, the benchmark data (the question samples of
the four question-answering benchmarks are rebuilt by a fetch script, Section 4.8), the
model weights, and every model call log. The paper's LaTeX source is not part of this
repository; the table bodies are written as LaTeX fragments under `results/tables/`.

## 2. Environment

**Analysis.** Python 3.14.5 with numpy 2.4.2, scipy 1.18.0, scikit-learn 1.9.0, matplotlib
3.11.0, pillow 12.2.0 and pandas 3.0.5 (`requirements.txt`). The figure scripts call
`pdftoppm` (poppler) and `pdfcrop` (TeX Live). `results_embed.py` reads embeddings written
by `harness/tools/embed_artifacts.py`, and `results_cost.py` and `embed_artifacts.py` need
`sentence-transformers` (6.0.1) with torch and the model
`sentence-transformers/all-MiniLM-L6-v2`, named by `EMBED_MODEL` or
`COST_EMBED_MODEL` (a Hugging Face name or a local folder).

    python3 -m venv .venv-analysis && . .venv-analysis/bin/activate
    pip install -r requirements.txt

**Loops.** The Qwen3.5 families (every family but MLAgentBench-Kaggle) ran on GH200 GPUs,
one GPU per run, in a virtual environment of Python 3.12 with vLLM 0.28 and torch 2.13
(CUDA 13 build; the machines had a CUDA 12.7 driver, so NVIDIA's forward-compatibility
package was put on the library path before sourcing `scripts/serve.sh`), plus `datasets`
5.0.0 for BigCodeBench-Hard and the hub downloads, pyarrow for the TheoremQA file, pandas
3.0.3 and scikit-learn 1.9.0 for the MLAgentBench scorers and the TravelPlanner checker
(`requirements-harness.txt`). The models are Qwen3.5 with 9B and 4B parameters in
bfloat16, from their Hugging Face folders, served by

    vllm serve $MODELS/Qwen3.5-9B --port 8000 --served-model-name qwen3.5:9b \
        --gpu-memory-utilization <share> --max-model-len <len> --max-num-seqs <n> \
        --dtype bfloat16 --reasoning-parser qwen3 --enable-prefix-caching \
        --limit-mm-per-prompt '{"image":0,"video":0}'

(`start_server` in `scripts/serve.sh`; the 4B likewise on port 8100). Every call is made
with thinking off and the model's own sampling settings (no temperature is sent), the
system message `Reply with JSON only.` except where a template says otherwise, and the
templates of the paper's prompt appendix, which are transcribed from the roles under
`harness/benchmarks/`: `control/llm_agents.py`, `control/vector_agents.py`,
`control/ship.py`, `control/twomass.py`, `arc_agi/roles.py`, `bigcodebench/roles.py`,
`mlagentbench/slim.py`, `travelplanner/roles.py` and `question_answering/roles.py`. The six
oldest cruise-control scenarios ran against an Ollama server (model tags `qwen3.5:9b` and
`qwen3.5:4b`, `harness/models/ollama.py`); the runner picks the backend from the URL. The
MLAgentBench-Kaggle family ran Claude Haiku 4.5 (`claude-haiku-4-5-20251001`, to which
`harness/models/claude_cli.py` pins the alias `haiku`; a reply from another model stops the
run) through the `claude` command-line interface (no tools, a working folder without
instructions, `CLAUDE_EFFORT=low`, `MAX_THINKING_TOKENS=1024`), its tabular scripts on a
CPU and its image scripts on a workstation with two GPUs under torch 2.11 (CUDA 12.8),
pandas and scikit-learn.

Placeholders (every machine-specific path was replaced by one of these):

| variable | meaning |
|---|---|
| `LOOP_ROOT` | the root of this repository; every run script sources `$LOOP_ROOT/scripts/serve.sh` and changes to `$LOOP_ROOT` |
| `MODELS` | the folder holding `Qwen3.5-9B` and `Qwen3.5-4B`; `$MODELS/hf-cache` is the Hugging Face cache |
| `VENV` | the vLLM virtual environment (default `$LOOP_ROOT/.venv`) |
| `PAR` | loops in flight per scenario of a question-answering family (default 40) |
| `LOOP_ROWS` | where the runners write the rows and the analysis finds them (default `results/loops/` of this repository) |
| `LOOP_EMBEDDINGS` | where `scripts/embed.sh` writes the embeddings and `results_embed.py` finds them (default `results/embeddings/`) |
| `LOOP_CACHE` | the loader's cache folder (default `results/cache`; empty turns it off) |
| `STOP_CACHE` | the cache of every rule's stops (default `results/cache/stops`; empty turns it off) |
| `LOGDIR`, `LOGS` | the log folder of a run script (default `results/logs/<family>/`) |
| `LOOP_WORKERS` | worker processes for loading and for applying the rules (default the cores minus two; 1 keeps one process) |
| `PAPER_TEX` | a copy of the paper's LaTeX source, for `tables.py --apply` |
| `EMBED_MODEL`, `COST_EMBED_MODEL` | the sentence-transformer (default `sentence-transformers/all-MiniLM-L6-v2`) |
| `TRAVELPLANNER_REPO` | the clone URL of the TravelPlanner benchmark's repository (Section 4.7) |
| `OLLAMA_HOST` | the host of the Ollama server of the six oldest cruise-control scenarios |
| `MLAB_WORK`, `MLAB_PY` | scratch folder and torch interpreter of the MLAgentBench-Kaggle image run script |
| `MLAB_REJECTED_FEEDBACK` | `0` has the same effect as `--no-rejected-feedback` (Section 4.5) |

Every script under `scripts/` changes to `$LOOP_ROOT` itself and writes its logs under
`$LOOP_ROOT/results/logs/<family>/`. The scripts hold the exact runner invocations that produced the
paper's rows, with those substitutions only; the scheduler wrappers they ran under are not
part of this repository, and where the paper's rows came from several runs at once on
several GPUs (the folders of one family below), a script runs the same invocations one
after another on one GPU.

## 3. Smoke test

    python3 smoke_test.py

runs in seconds on a CPU with numpy alone and checks, on synthetic inputs, that the
constants of Algorithm 1 follow from the two settings, that the sketch update of a round
is the sketch of the edit and accumulates along a path, that the coherence of a
directionless path sits at the closed formula of Theorem 2, that LoopStop stops a loop
that has settled within a few rounds of its settling, never stops one that keeps
changing in one direction, stops a loop that never changes at `2 Lambda* D = 40` rounds,
gives the same stop under a quality and its negation, and that the three baselines of
Table 1 return a round on the same trajectory. It prints `ALL CHECKS PASSED`.
`python3 -c "import prewarm_probe as p; p.part_6()"` from `analysis/` prints the
false-stop probabilities of the pre-warm-up paragraph, also without data.

## 4. Running the loops

Every runner writes one folder per scenario, `results/loops/<folder>/<scenario>/`, holding
`config.json` (every argument, the git commit, the start time), `rounds.jsonl` (one row per
round per loop, appended as each round completes), `calls.jsonl` (every model call: role,
prompt, reply) and `summary.json` (wall time and counts). The folder is named by the
runner's `--family` argument; a family whose runs were split by task or by seed spans
several folders (listed per family below and in `analysis/data.py`), since two runs must
never append to the same rows file. A row carries the seed, the round, `q_before`,
`q_after`, `delta`, `trigger` (the accept indicator, one when the round's change was
applied), `proposed`, and the artifact the loop holds after the round (`k_after` for the
gains, `grid` for ARC-AGI, `code` for the code loops and the MLAgentBench scripts, whose
editable section is under `section`, with `report.ok` recording whether the script ran,
`plan` for TravelPlanner, and `solution` with `answer` for the question-answering loops).
`--resume` continues every loop from its last row on disk, so a run cut by a time limit is
restarted as it is. The true quality is computed by the harness alone, and
`assert_no_leak` in every roles file refuses a prompt that carries it. A rows file that
grows past 100 MB can be split with `python harness/tools/split_rows.py <scenario folder>`
into `rounds.partNNN.jsonl`; the loaders read either form.

Every run script under `scripts/` for a Qwen3.5 family sources `scripts/serve.sh`, which starts one
vLLM server per model on the one GPU (`start_both_models`: the 9B at 0.55 of the memory on
port 8000, then the 4B at 0.30 on port 8100 once the 9B answers), waits for the ports, and
stops the servers at the end. Set `LOOP_ROOT`, `MODELS` and `VENV`, run the script with
`bash scripts/<family>.sh`, and look at a run's first attempts within its first half hour:
`harness/tools/check_runner.py` scores every reference solution before a code run, each
family's scorer or plant has a canary that the run scripts call first, and
`FirstAttemptWatch` in every runner stops a scenario whose first attempts collapse.

The scenarios are named by mechanism and model sizes: `none` (every proposal applied),
`simgate` (the simulation-based evaluator, on the `full` or the `narrow` criterion),
`gate` (the model evaluator), `inspector`, `testgate` (the visible tests) and `valgate`
(the validation check), followed by the generator's size and, for `gate` and `inspector`,
the evaluator's.

### 4.1 Cruise control (`cruise-control`, ten scenarios, 20 seeds, 100 rounds reported)

`scripts/cruise_control.sh` runs the ten scenarios. The six without a model evaluator,
`none-{4b,9b}`, `simgate-comfort-{4b,9b}` (the full criterion) and
`simgate-speed-{4b,9b}` (the narrow criterion), ran with `harness/runners/run_control.py`
against an Ollama server (`OLLAMA_HOST`) for 300 rounds, of which the paper uses the
first 100 (`data.CONTROL_ROUNDS`). The four with a model evaluator or an inspector,
`gate-9b-{4b,9b}` and `inspector-9b-{4b,9b}`, ran against vLLM for 100 rounds on one
GPU holding both models, with `--evidence response` and `--max-factor 2
--bounded-inspector`, about six minutes of loop time per scenario once the servers are
up. The plant is simulated in `harness/benchmarks/control/plant.py` and needs no data.

### 4.2 Cart-pole (`cartpole`, ten scenarios, 20 seeds, 100 rounds reported)

`scripts/cartpole.sh` runs the ten scenarios on one GPU holding both models: `none-{9b,4b}`,
`simgate-{full,narrow}-9b`, `gate-9b-{9b,4b}` and `inspector-9b-{9b,4b}` for 200
rounds, of which the paper uses the first 100, and `simgate-{full,narrow}-4b` for 100
rounds. Minutes of loop time per scenario. The plant is simulated in
`harness/benchmarks/control/plant.py`.

### 4.3 ARC-AGI (`arc-agi` and `arc-agi-b`, six scenarios, 400 tasks, 20 seeds, 60 rounds)

Clone the public ARC-AGI-1 repository, https://github.com/fchollet/ARC-AGI (Apache License
2.0), into `data/ARC-AGI` (`git clone https://github.com/fchollet/ARC-AGI data/ARC-AGI`); the roles read `data/ARC-AGI/data/evaluation/<task>.json`. `scripts/arc.sh`
runs all 400 evaluation tasks (`harness/benchmarks/arc_agi/tasks_all.json`) under the six
scenarios `none-{9b,4b}`, `gate-9b-{9b,4b}`, `inspector-9b-{9b,4b}` (a 9B generator, the
evaluator or inspector 9B or 4B), 20 seeds, 60 rounds, `--max-model-len 32768`, on one
GPU holding both models. The whole family is on the order of 200 GPU-hours, so run the
scenarios as separate invocations on separate GPUs, or split the task list, giving every
invocation that runs at the same time its own `--family` name and listing every
folder in `analysis/data.py`'s `ARC`. The paper's rows were produced in two folders, which
the loader unions: `arc-agi` holds the first 120 tasks and the first half of the remaining
280, and `arc-agi-b` the second half, so `data.ARC` lists both, and a folder whose rows are
absent is skipped. A loop whose first attempt gives no grid ends at round 0 and is left
out by the loader. `--parallel` sets the loops in flight; a 9B server alone stalled at
start under bursts of 160 or more concurrent loops, so 96 is a safe value with both
servers on one GPU.

### 4.4 BigCodeBench-Hard (`bigcodebench-hard` and three seed folders, six scenarios, 112 tasks, 20 seeds, 60 rounds)

`harness/runners/run_bigcodebench.py` loads `bigcode/bigcodebench-hard`, split `v0.1.4`,
through `datasets`. The family is every task of the hard split whose test suite runs in
the sandbox with the benchmark's own solution,
`harness/benchmarks/bigcodebench/tasks_bcb_hard_112.json` (`select_tasks.py` and
`screen_tasks.py` in the same folder are the scripts that select the tasks whose reference
solution passes its own tests in the sandbox, from which the machine's own check kept
112; they write `results/bigcodebench/usable_tasks.json` and `screened_tasks.json`). Run `python harness/tools/check_runner.py` first, which scores every reference
solution on the machine, then `scripts/bigcodebench_hard.sh`: one GPU holding both models, the
scenarios `none-{9b,4b}`, `testgate-{9b,4b}` (the visible-tests evaluator),
`gate-9b-9b` and `inspector-9b-9b`, with `--feedback public --public-share 0.4
--gate-threshold strict --rounds 60`, seeds 0 to 4 into `bigcodebench-hard` and seeds 5 to
9, 10 to 14 and 15 to 19 into `bigcodebench-hard-s05`, `-s10` and `-s15` (`--seed-start`;
a seed labels the loop and draws no random state, so a block of seeds gives the same loops
in whatever run it is launched). Candidate tests run under an 8 GB address-space cap with
single-thread BLAS (`harness/benchmarks/bigcodebench/oracle.py`), 90 s each, so the machine
needs many cores (72 were used). About a day per block of five seeds on one GPU; a run
that is stopped is restarted with `--resume`.

### 4.5 MLAgentBench-Kaggle (`mlagentbench-kaggle-tabular` and `mlagentbench-kaggle-images`, four scenarios, six tasks, 10 seeds, 60 rounds)

The task statements and starter scripts of the six Kaggle tasks are MLAgentBench's own
(MIT License), under `harness/benchmarks/mlagentbench/task_files/<task>/`. The data
descriptions describe the competitions' data and are not included:

    bash harness/tools/fetch_mlagentbench_files.sh

fetches them from MLAgentBench at the commit the loops ran with into
`data/mlagentbench/<task>/`, and `tasks.py` stops with a message that names this script when
one is missing. The data rows are not included either. Download each competition's data from
Kaggle, after accepting that competition's rules on its Kaggle page, and put its training
set into `data/mlagentbench/<task>/` (`harness/benchmarks/mlagentbench/tasks.py` splits it per
seed into a visible four fifths and a hidden fifth). The rules limit the use of the data:
house-price, parkinsons-disease and fathomnet are for non-commercial use only (the AMP-PD data
also fall under the AMP-PD data use agreement, and the FathomNet images are CC BY-NC-ND 4.0
and its annotations CC BY-ND 4.0), feedback is for competition use only, and
spaceship-titanic and identify-contrails may be used for any purpose under CC BY 4.0
(`THIRD_PARTY_NOTICES.md`).

- `house-price`: `train.csv` of house-prices-advanced-regression-techniques;
  `spaceship-titanic`: `train.csv` of spaceship-titanic.
- `feedback`: `train.csv` of feedback-prize-english-language-learning;
  `parkinsons-disease`: `train_clinical_data.csv`, `train_proteins.csv`,
  `train_peptides.csv` and `supplemental_clinical_data.csv` of
  amp-parkinsons-disease-progression-prediction.
- `fathomnet`: `harness/tools/fetch_fathomnet.sh` downloads the competition's zip through
  the Kaggle API (`fathomnet-out-of-sample-detection`, needs `~/.kaggle/kaggle.json`)
  and the training images from FathomNet's public URLs; `python
  harness/tools/fetch_fathomnet_images.py --root data/mlagentbench/fathomnet` fetches the
  same images sixteen at a time, resumable (`harness/tools/fathomnet_download_images.py`
  is the competition's one-at-a-time downloader from fathomnet/fgvc-comp-2023, which the
  shell script calls).
- `identify-contrails`: `python harness/tools/convert_contrails.py --out
  data/mlagentbench/identify-contrails --shards validation:0-99 train:0-8` converts
  Google's public OpenContrails TFRecords (the competition's data, about 25 GB of
  shards) into the per-record files the starter reads, 3,701 records;
  `harness/tools/fetch_contrails.py` is the slower per-file Kaggle route.

Claude Haiku 4.5 fills every role through the `claude` command-line interface, which must
be logged in on the machine that runs the loops; the run scripts set `CLAUDE_EFFORT=low`,
`MAX_THINKING_TOKENS=1024` and a spending cap `CLAUDE_BUDGET_USD` per scenario process. The
four scenarios are `none-haiku`, `valgate-haiku` (the validation check), `gate-haiku-haiku`
and `inspector-haiku-haiku`, ten seeds, sixty rounds, run by
`harness/runners/run_mlagentbench.py`.

- The four tabular tasks: `bash scripts/mlagentbench_tabular.sh` (CPU only; the four scenarios
  run at once, `TASK=tabular SEEDS=10 PARALLEL=6` by default, about 2 USD of model usage
  per loop). The tabular rows were recorded without the block that shows the generator
  what its last rejected proposal printed; the run script passes `--no-rejected-feedback`
  (or set `MLAB_REJECTED_FEEDBACK=0`), which reproduces that harness, as the prompt
  appendix of the paper states.
- The two image tasks: `TASK=images SEEDS=10 PARALLEL=3 GPUS=0,0,1 MLAB_PY=<torch venv
  python> MLAB_WORK=<scratch> bash scripts/mlagentbench_images.sh` on a machine with GPUs
  (three loops per scenario in flight, about 22 hours per scenario for three seeds,
  about 2 USD of model usage per loop). These rows were recorded with the
  rejected-proposal block (the default). A script that runs past 1,200 s on fathomnet
  or 1,800 s on identify-contrails counts as a script that did not run.

`--seeds N` runs seeds 0 to N-1 and `--first-seed` starts later, so seeds can be added to
a folder with `--resume`. The loader (`data.MLAB_HAIKU`) joins the two folders and, since
the harness holds the last script that ran, carries the quality of that script forward
over rounds whose script did not run (`data.DELIVER_LAST_RUNNING`).

### 4.6 Ship heading and two-mass spring (`ship-heading`, `two-mass-spring`, ten scenarios each, 20 seeds, 100 rounds)

The two further controller families take cart-pole's ten scenarios: `none-{9b,4b}`,
`simgate-{full,narrow}-{9b,4b}`, `gate-9b-{9b,4b}` and `inspector-9b-{9b,4b}` (the
evaluator's size last), with `--evidence response` and, for the inspector, `--max-factor
2`. `scripts/ship_heading.sh` runs `harness/runners/run_ship_heading.py` on the ship-heading
autopilot (Nomoto's first-order yaw model, three gains,
`harness/benchmarks/control/ship.py`) and `scripts/two_mass_spring.sh` runs
`harness/runners/run_two_mass_spring.py` on the two-mass spring drive (a drive cart moving a
load through a spring, five gains, `harness/benchmarks/control/twomass.py`), each on one
GPU holding both models, after a canary that checks the plant's scorer. The plants are
simulated and need no data; the rows carry `k_after` as cruise control and cart-pole do.

### 4.7 TravelPlanner (`travelplanner` and twelve seed folders, six scenarios, 180 queries, 10 seeds, 60 rounds)

`TRAVELPLANNER_REPO=<clone URL> bash harness/tools/fetch_travelplanner.sh` clones the
benchmark's public repository (OSU-NLP-Group/TravelPlanner on GitHub) into
`data/TravelPlanner` at the commit the loops ran with (its evaluation code is the checker
of `harness/benchmarks/travelplanner/checker.py`), fetches `train.csv` and
`validation.csv` from the hub (`osunlp/TravelPlanner`), and asks for the benchmark's
database, which its README links as a zip to unzip into the repository's root; `python -m
harness.benchmarks.travelplanner.checker --canary` then checks that the annotated plans
pass. The quality of a plan is the share of the query's commonsense and hard constraints
it passes under that checker. `scripts/travelplanner.sh` runs the six scenarios of the text
families, `none-{9b,4b}`, `gate-9b-{9b,4b}` and `inspector-9b-{9b,4b}`
(`scripts/text_common.sh`), with `harness/runners/run_travelplanner.py` on all 180 validation
queries: seeds 0 to 2 into `travelplanner`, and seeds 3 to 5, 6 and 7, and 8 and 9 over
four quarters of the queries (`harness/benchmarks/travelplanner/tasks_s3_{a,b,c,d}.json`,
the trip lengths balanced) into `travelplanner-s3a` to `travelplanner-s8d`, one folder per
quarter and seed block, `--max-model-len 32768`.

### 4.8 GPQA Diamond, SuperGPQA, SciBench and TheoremQA (six scenarios each, 10 seeds, 60 rounds)

`python harness/tools/fetch_qa_data.py gpqa supergpqa scibench theoremqa` fetches the four
benchmarks from the Hugging Face hub and builds the samples the loops read, each by the
selection rule stated in its module under `harness/benchmarks/question_answering/`: GPQA
Diamond's 198 questions (`Idavidrein/gpqa`, gated: accept its terms and log in first) into
`data/gpqa/gpqa_diamond.csv`; SuperGPQA's stratified 700-question sample (`supergpqa.py`),
SciBench's 580 textbook problems (`scibench.py`) and TheoremQA's 688 questions with one
answer and no picture (`theoremqa.py`) into `data/<benchmark>/`. The artifact is the worked
solution with its final answer, and the quality is one when the answer is correct under the
benchmark's own rule (the option letter; within 5 percent of the reference on SciBench;
TheoremQA's `compare_answer_with_groundtruth`). `scripts/gpqa_diamond.sh`, `scripts/supergpqa.sh`,
`scripts/scibench.sh` and `scripts/theoremqa.sh` run `harness/runners/run_question_answering.py
--dataset <name>` under the six scenarios of the text families, after the scorer's canary,
with the question list split by index into parts (two for GPQA Diamond, three for the
others, one folder per part) and ten seeds in four blocks: seeds 0 to 2 into
`<family>-<part>`, seeds 3 to 5 into `<family>-s3<part>`, seeds 6 and 7 into
`<family>-s6<part>` and seeds 8 and 9 into `<family>-s8<part>` (`run_qa` in
`scripts/text_common.sh`). The family folders are `gpqa-diamond-*`, `supergpqa-*`,
`scibench-*` and `theoremqa-*`.

### 4.9 What the loaders fix

`analysis/data.py` sets what the analysis reads: `CONTROL_ROUNDS = 100` for the four
controller families, `ARC_SEEDS = 20`, `ARC_ROUNDS = 60`, `CODE_SEEDS = 20`,
`CODE_ROUNDS = 60` (a code loop short of sixty rounds is left out), `MLAB_SETTINGS` (10
seeds, 60 rounds for both MLAgentBench-Kaggle folders), `TEXT_SETTINGS` (the seeds, rounds
and first seed of every folder of the five text families, 60 rounds), and the folder and
scenario lists of every family: `CARTPOLE`, `PRIMARY` (cruise control), `SHIP`, `TWOMASS`,
`ARC`, `CODE_PILOT` (BigCodeBench-Hard), `MLAB_HAIKU`, `TRAVEL`, `GPQA`, `SUPERGPQA`,
`SCIBENCH` and `THEOREMQA`. A folder whose rows are absent is skipped. Loaded scenarios are
cached under `results/cache/`, keyed by the rows' sizes and modification times, the
loader's settings and the code of `analysis/data.py` and `loopstop/sketch.py`, so the first
analysis script after a change to the rows takes long (the sketching runs in parallel over
`LOOP_WORKERS` processes) and the rest seconds.

## 5. Embeddings and cost timings

`python harness/tools/embed_artifacts.py <family folder> <out dir>` embeds every artifact
of every loop of a family folder with `all-MiniLM-L6-v2` (one `.npz` per scenario, keyed by
`task|seed`), which `results_embed.py` reads from `results/embeddings/`. A text is embedded as
itself (a worked solution with its answer, `--field math`; a TravelPlanner plan rendered as
`analysis/data.py` renders it for the sketch, `--field plan`), a grid as its rows of
digits, and a controller's parameter vector (the `k_after` field of the rows, `--field
k_after`) as its entries rendered as text. `scripts/embed.sh` does this for every family folder
present under `results/loops/`, with the right field, into `results/embeddings/<family
folder>/`, on one GPU, under an hour per folder.

`scripts/cost.sh` runs `analysis/results_cost.py` on a machine with one GPU,
`OMP_NUM_THREADS=1` and `LOOP_ROWS` pointing at the rows: for every family it times the
sketch update, the rule's own computation per round, and the embedding of the same
artifacts on one CPU thread and on the GPU, and takes the loop's own round from the wall
time in each scenario's `summary.json` (`RESUMED_ROWS_BEFORE` corrects the rows a resumed
run had before it). `--only=<family>,...` times some families and writes
`results/analysis/cost_<families>.json`, which `tables.py` merges into `cost.json`, later
files winning; `--loop-only` recomputes the loop's round alone without a GPU. `tables.py`
turns the timings into the cost tables, and `python3 table_cost.py` prints them per family.

## 6. The analysis chain

Run from `analysis/` (`cd analysis`), in this order. Every script reads the rows written by
Section 4 under `results/loops/`, and the embedding step reads the files written by Section 5, so
none of them can run before those steps. Every result file below is written under
`results/analysis/`. Each script loads one family at a time, so that the memory stays near
that of the largest family (about 9 GB).

1. `python3 results_families.py` writes `families.json` and `fixed.json`: the threshold of
   every baseline fixed once for all twelve families (its grid value in `results.METHODS`
   of highest mean quality over the families) and LoopStop at its setting (`results.ALG`,
   memory 5 changes and tolerated delay 4 rounds), every rule of Table 1 on every family,
   each baseline cross-fitted on the other scenarios of its family at a cost of 0.002 per
   round, the ablation, the split of cruise control by evaluator, the paired differences,
   the best budget per scenario and its cross-fitted form, the memory-and-delay sweep, and
   every scenario on its own.
2. `python3 results_extra.py` writes `extra.json`: task success on ARC-AGI and
   BigCodeBench-Hard, quality against rounds for every rule over its whole grid and for
   LoopStop over its settings, the baselines capped at LoopStop's rounds, and the selection
   of every rule's setting with one family left out. It first checks that it reproduces
   Table 1 from `families.json`.
3. `python3 results_assumptions.py` writes `assumptions.json`: the checks of the
   assumptions behind LoopStop on the loops (the mean-ratio approximation, serial
   dependence, the delay from the plateau to the stop, changes on unrelated parts,
   coherence after the peak, and one direct check per assumption).
4. `python3 results_newfam.py` writes `newfam.json` for two supplementary experiments that
   no table of the paper reports (BigCodeBench-Hard with a 27B generator, folder
   `bigcodebench-hard-large`, and a file of four independent functions, folders
   `multifunc` and `multifunc-b`); their run scripts are not part of this repository, and
   the script skips a family whose folders are absent.
5. `python3 results_allocation.py` writes `allocation.json` (where each rule stops at its
   setting of Table 1, on the scenarios that apply every change and on those whose
   evaluator can reject, and three scenario means), from `extra.json`.
6. `python3 results_loopwise.py` writes `loopwise.json` (per scenario, the threshold of PoR
   and of PoU that suits it best, and each rule's stop against the scenario's peak round).
7. `python3 results_worst.py` writes `worst.json` (the quality each rule gives up against
   the best budget per scenario in its worst scenario of each family, with a jackknife
   standard error over seeds).
8. `python3 results_success.py` writes `success.json` (task success on ARC-AGI and
   BigCodeBench-Hard by each benchmark's own criterion, at the settings of Table 1). It
   reads the ARC-AGI evaluation tasks from `data/ARC-AGI`.
9. `python3 results_embed.py` writes `embed.json` from the embeddings.
10. `python3 results_cost.py` writes `cost.json` (`scripts/cost.sh`, on a GPU machine;
    Section 5).
11. `python3 results.py` writes `numbers.json` (the supporting numbers of the appendix,
    among them the three views of a cruise-control loop). Its `streams`, `endtoend` and
    `example` entries read the call logs of the cruise-control folder (`calls.jsonl`);
    when those are absent the script keeps the values of an existing `numbers.json`, and
    without one those three analyses raise. `python3 results_views.py` writes `views.json`
    from the same call logs: each of four views of the cruise-control loops alone,
    Algorithm 2 on the four views with and without its two checks, the share of loops in
    which each check drops a view, and the standard errors over the seeds.
12. `python3 results_delay.py` writes `delay.json`, which `tables.py` loads.
13. `python3 results_decline_phases.py` writes `decline_phases.json` (after
    `results_assumptions.py`, whose values it checks): the mean of the statistic y_k and the
    share of changes with y_k > 1 in four windows around each loop's best round, on the four
    controller families.
14. `python3 results_continue.py` writes `continue.json`: LoopStop at nine settings of the
    memory and the delay (rounds, quality, the share of loops that a later round would have
    improved, and the solves missed on ARC-AGI and BigCodeBench-Hard), and every loop
    continued 4 rounds, 16 rounds or to the budget after the stop.
15. `python3 results_tradeoff_select.py` writes `tradeoff_select.json` (after
    `results_extra.py`, whose stored sweep it reads): the memory and delay chosen on the
    other families under a cost per round or a limit on the mean rounds, scored on the
    family left out.
16. The figures, written under `results/figures/`: `python3 fig_quality.py` (Figure 2),
    `python3 fig_conditions.py`, `python3 fig_evidence.py`, `python3 fig_sweep.py` (from
    `families.json`), `python3 fig_tradeoff.py` (from `extra.json`), `python3
    fig_allocation.py` (Figure 3, from `allocation.json`), `python3 fig_assumptions.py`
    (from `assumptions.json`) and `python3 figures.py` (from the rows, `families.json` and
    `numbers.json`).
17. `python3 tables.py --write` saves every generated table body as a LaTeX fragment under
    `results/tables/<label>.tex` (`python3 tables.py` prints the bodies of the main tables,
    and `PAPER_TEX=<path> python3 tables.py --apply` rewrites the bodies inside a copy of
    the paper's LaTeX source, together with the fold columns of the rules table).

**The stop cache.** Most of the chain's time goes to computing the stop of every rule at
every setting on every loop. `stopcache.py` keeps the stops of each scenario under
`results/cache/stops/`, keyed by the scenario's loader key, the loops it holds, the rule,
its setting and a hash of the code that computes it, so that a change to one rule or to
one family's rows recomputes only those stops. `STOP_CACHE=` (empty) disables it, and
`LOOP_CACHE=` (empty) disables the loader's cache; delete `results/cache/` to start from
nothing.

`python3 results_sketch_settings.py <point>` for each point and then `--merge` computes
the sketch-settings paragraph of the appendix on cruise control and on seeds 0 to 4 of
BigCodeBench-Hard (3,360 loops); it is not part of the chain, since each
point recomputes every sketch of a family. `python3 prewarm_probe.py` is the probe of the
pre-warm-up evidence behind the paragraph and the theorem on the stop before the warm-up.

## 7. Where each table and figure comes from

Numbers are those of the published version; the LaTeX label in parentheses identifies the
same float if the numbering changes. "Through `tables.py`" means that `tables.py --write`
saves the body as `results/tables/<label>.tex`. Every script named here is under
`analysis/` unless its path says otherwise.

| in the paper | source |
|---|---|
| Table 1 (`tab:main`), Table G.4 (`tab:crossfit`), Table H.19 (`tab:ablate`), Table H.20 (`tab:honest`), Table H.28 (`tab:paired`), Table H.29 (`tab:split`), Table H.30 (`tab:percond`) | `results_families.py` (`families.json`, `fixed.json`) through `tables.py` |
| Table 2 (`tab:worst`) | `results_worst.py` (`worst.json`) through `tables.py` |
| Table 3 (`tab:cost`), Table H.13 (`tab:cost-families`) | `results_cost.py` (`cost.json`) and `results_embed.py` (`embed.json`) through `tables.py` |
| Table E.1 (`tab:example`) | `loopstop/example.py` (`python -m loopstop.example`, no data needed) |
| Table G.3 (`tab:settings`) and the constants of Algorithm 1 (`alg:stop`) | `loopstop.detect.settings_from(5, 4)` and `rho = mem / 2`; every threshold of a baseline is in `results.METHODS` and `fixed.json` |
| Table G.5 (`tab:rules`), its fold columns | `fixed.json` and `families.json` through `tables.py --apply` (`patch_rules`) |
| Table H.1 (`tab:decline`), Table H.3 (`tab:unrelated`), Table H.4 (`tab:resumed`), Table H.6 (`tab:meanratio`), Table H.7 (`tab:meanratio-corr`), Table H.8 (`tab:serial`), Table H.9 (`tab:delay-stop`) | `results_assumptions.py` (`assumptions.json`) through `tables_assumptions.py` and `tables.py` |
| Table H.2 (`tab:windows`) | `results_decline_phases.py` (`decline_phases.json`, its `windows` variant) through `tables_appendix.py` and `tables.py` |
| Table H.5 (`tab:continue`), Table H.26 (`tab:tau-d`) | `results_continue.py` (`continue.json`) through `tables_appendix.py` and `tables.py` |
| Table H.27 (`tab:select`) | `results_tradeoff_select.py` (`tradeoff_select.json`) through `tables_appendix.py` and `tables.py` |
| Table H.10 (`tab:success`) | `results_success.py` (`success.json`) and `results_extra.py` (`extra.json`) through `tables.py` |
| Table H.11 (`tab:streams`) | `results_views.py` (`views.json`) through `tables_appendix.py` and `tables.py` |
| Table H.12 (`tab:embed`) | `results_embed.py` (`embed.json`) through `tables.py` |
| Table H.14 (`tab:tradeoff-limits`), Table H.15 (`tab:capped`), Tables H.22 to H.25 (`tab:lofo`, `tab:lofo-choices`, `tab:lofo-cost`, `tab:lofo-cost-choices`) | `results_extra.py` (`extra.json`) through `tables.py` |
| Table H.16 (`tab:threshold-range`) | `results_loopwise.py` (`loopwise.json`) through `tables.py` |
| Table H.17 (`tab:allocation`), Table H.18 (`tab:allocation-examples`) | `results_allocation.py` (`allocation.json`) through `tables.py` |
| Table H.21 (`tab:selection`) | the LoopStop sweep of `results_families.py` (`fixed.json`, `tables.LoopStop`), set by hand |
| Figure 1 (`fig:construction`), Figure G.1 (`fig:pipeline`), Figure H.1 (`fig:problem`), Figure H.6 (`fig:detector`) | `figures.py` |
| Figure 2 (`fig:quality`) | `fig_quality.py` |
| Figure 3 (`fig:tradeoff`), Figure H.4 (`fig:allocation-examples`) | `fig_allocation.py` from `allocation.json` |
| Figure H.2 (`fig:meanratio`) | `fig_assumptions.py` from `assumptions.json` (`fig_meanratio.pdf`) |
| Figure H.3 (`fig:tradeoff-all`) | `fig_tradeoff.py` from `extra.json` |
| Figure H.5 (`fig:sweep`) | `fig_sweep.py` from `families.json` |
| Figures H.7 to H.18 (`fig:cond-*`, one per family) | `fig_conditions.py` |
| Figures H.19 to H.30 (`fig:evid-*`, one per family) | `fig_evidence.py` |

Tables B.1 (`tab:notation`), G.1 (`tab:quality`) and G.2 (`tab:loops`) describe the notation
and the setup and hold no measured value.
