"""The runner for the question-answering loops: GPQA Diamond, SuperGPQA, SciBench and
TheoremQA (``--dataset``).

    python harness/runners/run_question_answering.py --family gpqa-diamond-a --dataset gpqa --condition none-9b \
        --generator qwen3.5:9b --mechanism none --start 0 --n-tasks 99 --seeds 3 \
        --rounds 60 --server http://127.0.0.1:8000 --parallel 40

One loop per problem and seed. The artifact is the worked solution with its
final answer, the quality is one when that answer is correct under the benchmark's
own rule and zero otherwise, and no role sees the reference. Every round is appended to
``rounds.jsonl`` with the solution the loop holds, ``--resume`` skips complete
loops and continues cut ones from their last recorded solution.

Guards: the canary checks that every reference answer parses and scores one
against itself, and a condition stops itself once twelve first attempts are in
and fewer than a fifth of them parse to a number.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.models.clients import backend_for, resolve_url  # noqa: E402
from harness.models.ollama import OllamaClient  # noqa: E402
from harness.models.vllm_client import VLLMClient  # noqa: E402
from harness.benchmarks.question_answering import gpqa, scibench, supergpqa, theoremqa  # noqa: E402
from harness.benchmarks.question_answering import roles as G  # noqa: E402
from harness.core.record import RunFolder, call_row  # noqa: E402

NUM_CTX, NUM_PREDICT = 16_384, 4_096   # GPQA answers without a thinking trace ran past 4k in one loop in ten


def make_client(model: str, url: str, temperature, think: bool):
    if backend_for(url) == "vllm":
        return VLLMClient(base_url=url, model=model, num_ctx=NUM_CTX,
                          temperature=temperature, num_predict=NUM_PREDICT,
                          think=think, timeout=600.0)
    return OllamaClient(base_url=url, model=model, num_ctx=NUM_CTX,
                        temperature=temperature, num_predict=NUM_PREDICT,
                        think=think, keep_alive="30m")


LOADERS = {"gpqa": gpqa.load_problems, "supergpqa": supergpqa.load_problems,
           "scibench": scibench.load_problems, "theoremqa": theoremqa.load_problems}
TASKS = {"gpqa": "GPQA Diamond, intrinsic self-correction",
         "supergpqa": "SuperGPQA, intrinsic self-correction",
         "scibench": "SciBench, intrinsic self-correction",
         "theoremqa": "TheoremQA, intrinsic self-correction"}
#: datasets whose option order is shuffled per seed (the loader takes ``seed``); GPQA
#: Diamond's loops use the option order of seed 0 for every seed
PER_SEED = {"supergpqa"}
#: the fewest and the most options a question of each dataset may show
MIN_OPTIONS: dict = {}
MAX_OPTIONS: dict = {}
#: datasets scored by their own module (a number within a tolerance); each module's
#: ``canary_ok`` checks every reference under that scorer
SCORERS = {"scibench": scibench.score, "theoremqa": theoremqa.score}
CANARIES = {"scibench": scibench.canary_ok, "theoremqa": theoremqa.canary_ok}


def _choice_ok(dataset: str, seeds=(0, 1, 2)) -> bool:
    """Every SuperGPQA reference parses against its own letters, the shuffled option
    under the reference letter is the reference text for every seed, and no prompt
    carries the reference beyond the option list."""
    bad = 0
    for s in seeds:
        for p in LOADERS[dataset](seed=s):
            L = p["letters"]
            # an option may span several lines (SuperGPQA's LaTeX), so the whole option is matched
            shown = f"\n({p['gold']}) {p['reference']}\n" in "\n" + p["question"] + "\n"
            if not (MIN_OPTIONS.get(dataset, 3) <= len(L) <= MAX_OPTIONS.get(dataset, 10) and p["gold"] in L and G.parse_letter(p["gold"], L) == p["gold"]
                    and shown):
                bad += 1
            # the question is the only problem text a prompt carries
            rest = G.MathSolver(None, p).prompt(None).replace(p["question"], "")
            if "reference" in rest.lower() or f"({p['gold']})" in rest or L[-1] not in G.format_choice(L):
                bad += 1
    print(f"{dataset} canary: {bad} questions fail the letter, shuffle or prompt check over seeds {seeds}")
    return bad == 0


def canary(dataset: str, seeds=(0, 1, 2)) -> int:
    if dataset not in LOADERS:
        print(f"unknown dataset {dataset!r}\nSCORER_CANARY_FAILED", flush=True)
        return 1
    ps = LOADERS[dataset]()
    if dataset in CANARIES:
        ok = len(ps) if CANARIES[dataset]() else -1
        print(f"scorer canary: {max(ok, 0)}/{len(ps)} reference answers parse and score one")
    else:
        ok = sum(1 for p in ps if p["gold"] is not None and G.correct(p["gold"], p["gold"]))
        print(f"scorer canary: {ok}/{len(ps)} reference answers parse and score one")
    if dataset in PER_SEED and not _choice_ok(dataset, tuple(seeds)):
        ok = -1
    if ok < len(ps):
        print("SCORER_CANARY_FAILED", flush=True)
        return 1
    print("SCORER_CANARY_OK", flush=True)
    return 0


class FirstAttemptWatch:
    def __init__(self, n: int = 12, baseline=None):
        self.n, self.baseline = n, baseline
        self.lock = threading.Lock()
        self.seen: list = []
        self.tripped = None

    def record(self, ok: bool) -> None:
        with self.lock:
            self.seen.append(bool(ok))
            if self.tripped or len(self.seen) < self.n:
                return
            share = sum(self.seen) / len(self.seen)
            if share < 0.2 or (self.baseline is not None and share < 0.5 * self.baseline):
                self.tripped = (f"{sum(self.seen)} of {len(self.seen)} first attempts parse to a "
                                f"number" + (f", against a share of {self.baseline:.2f} on disk"
                                             if self.baseline is not None else ""))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True)
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="none", choices=["none", "gate", "inspector"])
    p.add_argument("--n-tasks", type=int, default=200)
    p.add_argument("--start", type=int, default=0, help="first problem index of the test split")
    p.add_argument("--seeds", type=int, default=1,
                   help="number of seeds, run as seed-start .. seed-start+seeds-1")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--gen-temp", type=float, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--server", required=True)
    p.add_argument("--eval-server", default=None)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-canary", action="store_true")
    p.add_argument("--think", default="none", choices=["none", "generator", "evaluator", "both"])
    p.add_argument("--dataset", required=True, choices=sorted(LOADERS))
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if not a.skip_canary and canary(a.dataset, tuple(range(a.seed_start, a.seed_start + a.seeds))) != 0:
        return 2
    url = resolve_url(a.server)
    eval_url = resolve_url(a.eval_server) if a.eval_server else url
    loader = LOADERS[a.dataset]
    problems = loader(a.n_tasks, a.start)
    seed_range = range(a.seed_start, a.seed_start + a.seeds)
    by_seed = ({s: loader(a.n_tasks, a.start, seed=s) for s in seed_range}
               if a.dataset in PER_SEED else {s: problems for s in seed_range})
    rf = RunFolder(a.issue, a.short, condition=a.condition,
                   overwrite=a.overwrite, resume=a.resume)
    done_pairs, partial, baseline = set(), {}, None
    if a.resume:
        rf.repair("rounds.jsonl")
        ok = n0 = 0
        for r in rf.read_rounds():
            k = (r["task_id"], r["seed"])
            if k not in partial or r["round"] > partial[k]["round"]:
                partial[k] = r
            if r["round"] == 0:
                n0 += 1
                ok += int(r.get("answer") is not None)
        done_pairs = {k for k, r in partial.items() if r["round"] + 1 >= a.rounds}
        partial = {k: r for k, r in partial.items() if k not in done_pairs}
        baseline = ok / n0 if n0 >= 12 else None
    watch = FirstAttemptWatch(baseline=baseline)
    rf.write_config(
        task=TASKS[a.dataset], generator=a.generator,
        evaluator=a.evaluator, mechanism=a.mechanism, seeds=a.seeds, seed_start=a.seed_start, rounds=a.rounds,
        task_ids=[p["task_id"] for p in problems], n_tasks=len(problems),
        gen_temperature=(a.gen_temp if a.gen_temp is not None else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None else "model default (none sent)"),
        think=a.think, server=a.server, eval_server=a.eval_server, gen_url=url,
        eval_url=eval_url, num_ctx=NUM_CTX, num_predict=NUM_PREDICT, parallel=a.parallel,
        resumed=bool(a.resume),
        quality="one when the final answer matches the reference, zero otherwise", dataset=a.dataset,
        trigger_meaning=("A=1 when a repair was applied" if a.mechanism == "inspector"
                         else "A=1 when the change was applied"),
        argv=" ".join(sys.argv[1:]))
    lock = threading.Lock()
    t0 = time.time()
    failures: list = []

    def run_pair(problem: dict, seed: int):
        if watch.tripped:
            return
        task_id = problem["task_id"]
        prev = partial.get((task_id, seed))
        calls: list = []
        gen = G.MathSolver(make_client(a.generator, url, a.gen_temp,
                                       a.think in ("generator", "both")), problem, log=calls)
        ev = None
        if a.mechanism != "none":
            ev_client = make_client(a.evaluator or a.generator, eval_url, a.eval_temp,
                                    a.think in ("evaluator", "both"))
            ev = (G.MathCritic if a.mechanism == "inspector" else G.MathGate)(
                ev_client, problem, log=calls)

        def emit(round_no: int, **kw):
            row = {"task_id": task_id, "seed": seed, "round": round_no,
                   "condition": a.condition, "mechanism": a.mechanism, "model": a.generator, **kw}
            if "delta" in row:
                row.setdefault("improving", bool(row["delta"] > 0))
            with lock:
                rf.append_round(row)
                if row.get("proposed"):
                    rf.append_proposal(row)
                for c in calls:
                    rf.append_call(call_row(seed=seed, round=round_no, condition=a.condition,
                                            task_id=task_id, **c))
                calls.clear()

        def quality(sol: G.Solution) -> float:
            if a.dataset in SCORERS:
                return SCORERS[a.dataset](sol.answer, problem)
            return 1.0 if G.correct(sol.answer, problem["gold"]) else 0.0

        if prev is not None and prev.get("solution") is not None:
            kind = problem.get("kind")
            current = G.Solution(prev["solution"], G.parse_letter(prev.get("answer"), problem.get("letters", "ABCD"))
                                 if kind == "choice" else prev.get("answer") if kind == "text"
                                 else G.parse_float(prev.get("answer")) if kind == "float"
                                 else G.parse_number(prev.get("answer")))
            q, first = float(prev["q_after"]), int(prev["round"]) + 1
        else:
            try:
                current = gen.propose(None)
            except Exception as exc:                            # noqa: BLE001
                emit(0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False, trigger=0,
                     solution=None, answer=None,
                     note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
                watch.record(False)
                return
            q = quality(current)
            emit(0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1,
                 solution=current.text, answer=current.answer)
            watch.record(current.answer is not None)
            first = 1
        for t in range(first, a.rounds):
            q_before = q
            extra: dict = {}
            try:
                if a.mechanism == "inspector":
                    instruction = ev.inspect(current)
                    extra["instruction"] = instruction
                    if instruction is None:
                        emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False,
                             trigger=0, solution=current.text, answer=current.answer, **extra)
                        continue
                    cand = gen.propose(current, instruction=instruction)
                    verdict = True
                else:
                    cand = gen.propose(current)
                    verdict = True if a.mechanism == "none" else bool(ev(current, cand, q_before))
            except Exception as exc:                            # noqa: BLE001
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0,
                     solution=current.text, answer=current.answer,
                     note=f"{type(exc).__name__}: {exc}"[:300], **extra)
                continue
            q_new = quality(cand)
            if verdict:
                current, q = cand, q_new
            emit(t, q_before=q_before, q_after=q, delta=float(q_new - q_before), proposed=True,
                 trigger=int(bool(verdict)), solution=current.text, answer=current.answer,
                 solution_proposed=cand.text, answer_proposed=cand.answer, **extra)

    jobs = [(p, s) for s in seed_range for p in by_seed[s] if (p["task_id"], s) not in done_pairs]
    print(f"{a.condition}: {len(jobs)} loops of {a.rounds} rounds "
          f"({len(done_pairs)} complete on disk, {len(partial)} continued)", flush=True)
    if baseline is not None:
        print(f"{a.condition}: first attempts on disk parse at a share of {baseline:.2f}, "
              f"the alarm is set at half of that", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_pair, p, s): (p["task_id"], s) for p, s in jobs}
        for f in futs:
            try:
                f.result()
            except Exception as exc:                            # noqa: BLE001
                failures.append(f"{futs[f]}: {type(exc).__name__}: {exc}")
                print(f"  {futs[f]} failed: {exc}", flush=True)
            done += 1
            if done % 20 == 0:
                print(f"  [{done}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
            if watch.tripped:
                print(f"  FIRST ATTEMPTS COLLAPSED, stopping this condition: {watch.tripped}",
                      flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    rows = rf.read_rounds()
    by_round: dict = {}
    for r in rows:
        by_round.setdefault(r["round"], []).append(float(r["q_after"]))
    mean_q = {str(k): round(sum(v) / len(v), 4) for k, v in sorted(by_round.items())}
    summary = {"condition": a.condition, "n_rows": len(rows), "n_loops": len(jobs),
               "failures": failures, "mean_q_by_round": mean_q,
               "stopped_early": watch.tripped, "wall_s": round(time.time() - t0, 1)}
    rf.write_summary(summary)
    rf.write_readme(f"# {a.short}, scenario `{a.condition}`\n\n"
                    f"```\n{json.dumps(summary, indent=1)[:3000]}\n```\n")
    print(f"\n{a.condition}: {len(rows)} rows, {len(failures)} failures, "
          f"{time.time() - t0:.0f}s -> {rf.path}", flush=True)
    if watch.tripped:
        print(f"{a.condition}: STOPPED EARLY, {watch.tripped}", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
