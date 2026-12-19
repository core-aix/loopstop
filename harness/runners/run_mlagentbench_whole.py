"""The runner for the MLAgentBench loops whose artifact is the whole modeling script (the
first design; run_mlagentbench.py, the bounded-section form, imports its helpers).

    python harness/runners/run_mlagentbench_whole.py --family mlagentbench-kaggle-tabular --task house-price \
        --condition none-9b --generator qwen3.5:9b --mechanism none \
        --seeds 3 --rounds 60 --server http://127.0.0.1:8000 --parallel 16

One loop per task and seed. The artifact is the modeling script, the evaluator
sees the two scripts and what they printed, the quality is the score of the
script's predictions on the hidden rows, and no role sees those rows. Rounds are
appended to ``rounds.jsonl`` with the script the loop holds under ``code``, so
the paper's code loader reads them; ``--resume`` skips complete loops and
continues cut ones from their last recorded script.

Mechanisms: none (every proposal applied), valgate (kept only if the printed
validation score improves, the benchmark's own check as an evaluator), gate (a
model accepts or rejects), inspector (a model names a problem and the fix is
applied). ``--server fake`` runs the loop with a canned script for a plumbing
check that needs no model.

Guards: the canary runs a filled starter through the sandbox and the scorer on
every task before anything starts, and a scenario stops itself once twelve
first attempts are in and fewer than a fifth of them ran to a submission.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.models.clients import backend_for, resolve_url  # noqa: E402
from harness.models.ollama import OllamaClient  # noqa: E402
from harness.models.vllm_client import VLLMClient  # noqa: E402
from harness.core.record import RunFolder, call_row  # noqa: E402
from harness.benchmarks.mlagentbench import roles as M  # noqa: E402
from harness.benchmarks.mlagentbench import sandbox, tasks  # noqa: E402

NUM_CTX, NUM_PREDICT = 32_768, 8_192   # raised from 16k and 4k, see mlagentbench/roles.LIMIT
FILL = {
    "house-price": "\nmodel = RandomForestRegressor(n_estimators=100, random_state=1)\nmodel.fit(train_X, train_y)\n"
                   "train_mae = mean_absolute_error(train_y, model.predict(train_X))\n"
                   "valid_mae = mean_absolute_error(valid_y, model.predict(valid_X))\n",
    "spaceship-titanic": "\nmodel = LogisticRegression(max_iter=1000)\nmodel.fit(ResourceX, TargetY)\n"
                         "train_accuracy = model.score(ResourceX, TargetY)\n"
                         "val_accuracy = model.score(ResourceX_test, TargetY_test)\n",
}


def filled_starter(task: dict) -> str:
    marker = "# ***********************************************\n# End"
    return task["starter"].replace(marker, FILL[task["name"]] + marker)


class FakeClient:
    """A stand-in model for the plumbing check: returns the filled starter, accepts
    every proposal, and never names a problem."""
    last: dict = {}

    def __init__(self, task):
        self.task = task

    @staticmethod
    def _reply(text):
        from harness.models.ollama import OllamaReply
        return OllamaReply(content=text, thinking="", prompt_eval_count=0, eval_count=0,
                           done_reason="stop", wall_s=0.0)

    def chat(self, system, user):
        return self._reply("```python\n" + filled_starter(self.task) + "\n```")

    def chat_json(self, system, user, required_keys=()):
        if "accept" in required_keys:
            return {"accept": True}, self._reply('{"accept": true}')
        return {"correct": False, "problem": "use more trees"}, self._reply('{"correct": false}')


#: one budget for every CLI client of a run, capped by CLAUDE_BUDGET_USD (default 30)
CLI_BUDGET = None


def make_client(model, url, temperature, think, task):
    if url == "fake":
        return FakeClient(task)
    if url == "claude":
        # Claude through the CLI (harness/models/claude_cli.py): the model is the CLI's name
        # ("haiku", "sonnet" or a full id), the effort "low" unless CLAUDE_EFFORT says
        # otherwise, and every call is charged against one budget for the run
        global CLI_BUDGET
        from harness.models.claude_cli import Budget, RoleClient
        import os
        if CLI_BUDGET is None:
            CLI_BUDGET = Budget(cap_usd=float(os.environ.get("CLAUDE_BUDGET_USD", "30")))
        return RoleClient(model, effort=os.environ.get("CLAUDE_EFFORT", "low"), budget=CLI_BUDGET,
                          workdir=os.environ.get("CLAUDE_WORKDIR"))
    if backend_for(url) == "vllm":
        return VLLMClient(base_url=url, model=model, num_ctx=NUM_CTX, temperature=temperature,
                          num_predict=NUM_PREDICT, think=think, timeout=600.0)
    return OllamaClient(base_url=url, model=model, num_ctx=NUM_CTX, temperature=temperature,
                        num_predict=NUM_PREDICT, think=think, keep_alive="30m")


def canary(names) -> int:
    ok = True
    for n in names:
        t = tasks.task_files(n)
        v, f, a = tasks.split(n, 0)
        b = tasks.baseline_error(n, v, a) if t["metric"] == "mae" else 1.0
        r = sandbox.run_script(filled_starter(t), v, f, t["val_line"], timeout=240)
        q = tasks.quality(n, r["submission"], a, b)
        print(f"canary {n}: ran={r['ok']} val={r['val']} quality={q:.3f} error={r['error']}", flush=True)
        ok = ok and r["ok"] and q > 0.0
    print("SCORER_CANARY_OK" if ok else "SCORER_CANARY_FAILED", flush=True)
    return 0 if ok else 1


class HarnessWatch:
    """Counts what the harness itself can get wrong, so that a run's first half hour
    shows it: proposals longer than the view the prompt gives (mlagentbench/roles.LIMIT),
    replies cut off at the output limit, and scripts that fail with a SyntaxError,
    which is what a rewrite from a truncated view produces. A line goes to the
    scenario's log every 25 proposals."""
    def __init__(self, every: int = 25):
        self.every, self.lock = every, threading.Lock()
        self.n = self.long = self.cut = self.syntax = 0

    def record(self, code: Optional[str], error: Optional[str], cut: bool = False) -> None:
        with self.lock:
            self.n += 1
            self.long += int(bool(code) and len(code) > M.LIMIT)
            self.cut += int(cut)
            self.syntax += int(bool(error) and error.startswith("SyntaxError"))
            if self.n % self.every == 0:
                print(f"  harness: {self.n} proposals, {self.long} over the {M.LIMIT}-char view, "
                      f"{self.cut} replies cut off, {self.syntax} syntax errors", flush=True)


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
                self.tripped = (f"{sum(self.seen)} of {len(self.seen)} first attempts ran to a "
                                f"submission" + (f", against a share of {self.baseline:.2f} on disk"
                                                 if self.baseline is not None else ""))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--task", default="both", choices=["both", "all", "images", "tabular", "fathomnet", "identify-contrails", "house-price", "spaceship-titanic",
                                                     "feedback", "parkinsons-disease"])
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True)
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="none", choices=["none", "valgate", "gate", "inspector"])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--first-seed", type=int, default=0,
                   help="run seeds from this index up to --seeds, e.g., one added seed beside a running job")
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--gen-temp", type=float, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--server", required=True)
    p.add_argument("--eval-server", default=None)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--script-timeout", type=float, default=240.0)
    p.add_argument("--gpus", default="", help="GPU ids the scripts may use, e.g. 0,1; loops take turns")
    p.add_argument("--python", default=None, help="the interpreter that runs the scripts (a venv with torch)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--skip-canary", action="store_true")
    p.add_argument("--think", default="none", choices=["none", "generator", "evaluator", "both"])
    # the bounded-section runner only (run_mlagentbench.py): leave out the rejected-proposal
    # block of the generator's message, the version the paper's four tabular tasks ran
    # under, so that their added seeds match it
    p.add_argument("--no-rejected-feedback", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    names = (["house-price", "spaceship-titanic"] if a.task == "both"
             else list(tasks.TASKS) if a.task == "all" else [a.task])
    if not a.skip_canary and canary(names) != 0:
        return 2
    if a.seeds <= 0:      # a canary-only invocation writes no result folder
        return 0
    url = a.server if a.server in ("fake", "claude") else resolve_url(a.server)
    eval_url = (a.eval_server if a.eval_server in ("fake", "claude") else resolve_url(a.eval_server)) if a.eval_server else url
    specs = {n: tasks.task_files(n) for n in names}
    rf = RunFolder(a.issue, a.short, condition=a.condition, overwrite=a.overwrite, resume=a.resume)
    done_pairs, partial, held, baseline = set(), {}, {}, None
    if a.resume:
        rf.repair("rounds.jsonl")
        ok = n0 = 0
        for r in rf.read_rounds():
            k = (r["task_id"], r["seed"])
            if k not in partial or r["round"] > partial[k]["round"]:
                partial[k] = r
            # the script the loop holds is the one of its last accepted round, since
            # a rejected round records no code (a loop whose last row was a rejection
            # used to be restarted from round 0 here)
            if r.get("code") and (k not in held or r["round"] > held[k][0]):
                held[k] = (r["round"], r["code"])
            if r["round"] == 0:
                n0 += 1
                ok += int(bool(r.get("code")) and float(r.get("q_after", 0)) > 0)
        done_pairs = {k for k, r in partial.items() if r["round"] + 1 >= a.rounds}
        partial = {k: r for k, r in partial.items() if k not in done_pairs}
        baseline = ok / n0 if n0 >= 12 else None
    watch = FirstAttemptWatch(baseline=baseline)
    harness = HarnessWatch()
    rf.write_config(
        task="MLAgentBench tabular tasks (house-price, spaceship-titanic), script editing",
        generator=a.generator, evaluator=a.evaluator, mechanism=a.mechanism, seeds=a.seeds,
        rounds=a.rounds, task_ids=names, n_tasks=len(names), hidden_share=tasks.HIDDEN_SHARE,
        gen_temperature=(a.gen_temp if a.gen_temp is not None else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None else "model default (none sent)"),
        think=a.think, server=a.server, eval_server=a.eval_server, gen_url=url, eval_url=eval_url,
        num_ctx=NUM_CTX, num_predict=NUM_PREDICT, parallel=a.parallel, resumed=bool(a.resume),
        quality=("accuracy on the hidden rows for spaceship-titanic; one minus the remaining share "
                 "of the median predictor's absolute error on the hidden rows for house-price"),
        trigger_meaning=("A=1 when a repair was applied" if a.mechanism == "inspector"
                         else "A=1 when the change was applied"),
        argv=" ".join(sys.argv[1:]))
    lock = threading.Lock()
    t0 = time.time()
    failures: list = []

    def run_pair(name: str, seed: int):
        if watch.tripped:
            return
        task = specs[name]
        visible, hidden_x, answers = tasks.split(name, seed)
        base = tasks.baseline_error(name, visible, answers) if task["metric"] == "mae" else 1.0
        prev = partial.get((name, seed))
        calls: list = []
        gen = M.ScriptGenerator(make_client(a.generator, url, a.gen_temp, a.think in ("generator", "both"), task), task, log=calls)
        ev = None
        if a.mechanism in ("gate", "inspector"):
            ev_client = make_client(a.evaluator or a.generator, eval_url, a.eval_temp, a.think in ("evaluator", "both"), task)
            ev = (M.ScriptInspector if a.mechanism == "inspector" else M.ScriptGate)(ev_client, task, log=calls)

        def execute(code: str):
            r = sandbox.run_script(code, visible, hidden_x, task["val_line"], timeout=a.script_timeout)
            q = tasks.quality(name, r["submission"], answers, base)
            report = {k: r[k] for k in ("ok", "val", "error", "stdout")}
            return q, report

        def emit(round_no: int, **kw):
            row = {"task_id": name, "seed": seed, "round": round_no, "condition": a.condition,
                   "mechanism": a.mechanism, "model": a.generator, **kw}
            if "delta" in row:
                row.setdefault("improving", bool(row["delta"] > 0))
            with lock:
                rf.append_round(row)
                if row.get("proposed"):
                    rf.append_proposal(row)
                for c in calls:
                    rf.append_call(call_row(seed=seed, round=round_no, condition=a.condition,
                                            task_id=name, **c))
                calls.clear()

        def slim(rep):
            return {"ok": rep["ok"], "val": rep["val"], "error": rep["error"]}

        if prev is not None and (name, seed) in held:
            current = held[(name, seed)][1]
            q, report = execute(current)   # re-run the held script so its report is at hand
            first = int(prev["round"]) + 1
        else:
            try:
                current = gen.propose(None)
            except Exception as exc:                            # noqa: BLE001
                emit(0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False, trigger=0, code=None,
                     note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
                watch.record(False)
                return
            q, report = execute(current)
            emit(0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1, code=current,
                 val=report["val"], report=slim(report))
            watch.record(report["ok"] and q > 0.0)
            first = 1
        for t in range(first, a.rounds):
            q_before = q
            extra: dict = {}
            try:
                if a.mechanism == "inspector":
                    instruction = ev.inspect(current, report)
                    extra["instruction"] = instruction
                    if instruction is None:
                        emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0,
                             code=None, val=report["val"], report=slim(report), **extra)
                        continue
                    cand = gen.propose(current, report, instruction=instruction)
                else:
                    cand = gen.propose(current, report)
            except Exception as exc:                            # noqa: BLE001
                harness.record(None, None, cut=isinstance(exc, M.TruncatedReply))
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0, code=None,
                     val=report["val"], report=slim(report),
                     note=f"{type(exc).__name__}: {exc}"[:300], **extra)
                continue
            q_new, cand_report = execute(cand)
            harness.record(cand, cand_report.get("error"))
            try:
                if a.mechanism == "none" or a.mechanism == "inspector":
                    verdict = True
                elif a.mechanism == "valgate":
                    verdict = M.validation_gate(task, report, cand_report)
                else:
                    verdict = bool(ev(current, report, cand, cand_report))
            except Exception as exc:                            # noqa: BLE001
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0, code=None,
                     val=report["val"], report=slim(report),
                     note=f"evaluator failed: {type(exc).__name__}: {exc}"[:300], **extra)
                continue
            if verdict:
                current, q, report = cand, q_new, cand_report
            emit(t, q_before=q_before, q_after=q, delta=float(q_new - q_before), proposed=True,
                 trigger=int(bool(verdict)), code=(current if verdict else None),
                 val=report["val"], report=slim(report), val_proposed=cand_report["val"],
                 report_proposed=slim(cand_report), code_proposed=cand, **extra)

    jobs = [(n, s) for s in range(a.first_seed, a.seeds) for n in names if (n, s) not in done_pairs]
    print(f"{a.condition}: {len(jobs)} loops of {a.rounds} rounds "
          f"({len(done_pairs)} complete on disk, {len(partial)} continued)", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_pair, n, s): (n, s) for n, s in jobs}
        for f in futs:
            try:
                f.result()
            except Exception as exc:                            # noqa: BLE001
                failures.append(f"{futs[f]}: {type(exc).__name__}: {exc}")
                print(f"  {futs[f]} failed: {exc}", flush=True)
            done += 1
            print(f"  [{done}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
            if watch.tripped:
                print(f"  FIRST ATTEMPTS COLLAPSED, stopping this scenario: {watch.tripped}", flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    rows = rf.read_rounds()
    by_round: dict = {}
    for r in rows:
        by_round.setdefault(r["round"], []).append(float(r["q_after"]))
    mean_q = {str(k): round(sum(v) / len(v), 4) for k, v in sorted(by_round.items())}
    summary = {"condition": a.condition, "n_rows": len(rows), "n_loops": len(jobs), "failures": failures,
               "mean_q_by_round": mean_q, "stopped_early": watch.tripped, "wall_s": round(time.time() - t0, 1)}
    rf.write_summary(summary)
    print(f"{a.condition}: done, mean quality by round {mean_q}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
