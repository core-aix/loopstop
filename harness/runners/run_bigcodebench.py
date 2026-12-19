#!/usr/bin/env python3
"""The runner for the coding loop. One loop per task, all roles Claude via CLI.

Mechanisms:
  none        every proposal is applied. The bar every other arm must beat.
  gate        the evaluator accepts or rejects the proposed replacement
  inspector   the evaluator names one change, the generator applies it, nothing
              is rejected
  select      round-based best-of-N: the generator draws N candidates and the
              evaluator ranks them pairwise, keeping one. This is the mechanism
              the verifier literature uses and the one our best-attempt result
              describes.

Quality is the fraction of the task's hidden tests a solution passes, computed
only here and shown to nobody. Every round is flushed to disk as it completes,
so a killed run keeps everything finished, and `--resume` continues it.

    python harness/runners/run_bigcodebench.py \
        --condition none-sonnet --generator sonnet --mechanism none \
        --tasks 12 --rounds 8 --seeds 1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.models.claude_cli import (  # noqa: E402
    Budget, BudgetExhausted, ClaudeClient)
from harness.models.clients import resolve_url  # noqa: E402
from harness.models.local_text import LocalTextClient  # noqa: E402
from harness.benchmarks.bigcodebench.evalplus_oracle import EvalPlusOracle, load_evalplus  # noqa: E402
from harness.benchmarks.bigcodebench.oracle import BcbOracle  # noqa: E402
from harness.benchmarks.bigcodebench.roles import (  # noqa: E402
    CodeGate, CodeGenerator, CodeInspector, CodeSelector, TestGate)
from harness.core.record import RunFolder  # noqa: E402
from harness.paths import RESULTS  # noqa: E402

# the family's task list, used when no --tasks-file is given
USABLE = Path(__file__).resolve().parents[1] / "benchmarks" / "bigcodebench" / "tasks_bcb_hard_112.json"
SCREENED = RESULTS / "bigcodebench" / "screened_tasks.json"   # written by screen_tasks.py


class FirstAttemptWatch:
    """Stops a scenario early when its first attempts collapse.

    A broken runner, a dead server or a bad prompt shows up in the first attempt
    of every loop, long before a job's hours are spent. Once ``n`` first attempts
    are in, the scenario is stopped when fewer than a fifth of them pass a
    visible test or score above zero, or when that share is under half of what
    the rows already on disk show for the same scenario. An early run spent six
    GPU hours on zeros that this would have caught in minutes.
    """

    def __init__(self, n: int = 12, baseline: float | None = None):
        self.n, self.baseline = n, baseline
        self.lock = threading.Lock()
        self.seen: list = []
        self.tripped: str | None = None

    def record(self, ok: bool) -> None:
        with self.lock:
            self.seen.append(bool(ok))
            if self.tripped or len(self.seen) < self.n:
                return
            share = sum(self.seen) / len(self.seen)
            low = share < 0.2 or (self.baseline is not None and share < 0.5 * self.baseline)
            if low:
                self.tripped = (f"{sum(self.seen)} of {len(self.seen)} first attempts pass a "
                                f"visible test or score above zero"
                                + (f", against a share of {self.baseline:.2f} on disk"
                                   if self.baseline is not None else ""))


def first_attempt_baseline(rf) -> float | None:
    """Share of first attempts on disk that passed a visible test or scored."""
    ok, n = 0, 0
    try:
        rows = rf.read_rounds()
    except Exception:                                          # noqa: BLE001
        return None
    for r in rows:
        if r.get("round") == 0:
            n += 1
            ok += int((r.get("public") or 0) > 0 or (r.get("q_after") or 0) > 0)
    return ok / n if n >= 12 else None


def load_tasks(n: int, seed: int = 0, screened: bool = True):
    """Tasks the oracle can score and, by default, that the generator does not
    already solve on its first attempt. Without the second filter the loop is
    inert: the first folder had 12 of 25 tasks perfect at round 0 and 174 of
    175 later proposals changed the quality by exactly zero."""
    from datasets import load_dataset
    src = SCREENED if (screened and SCREENED.exists()) else USABLE
    ids = {u["task_id"] if isinstance(u, dict) else u for u in json.loads(src.read_text())}
    ds = [dict(r) for r in load_dataset("bigcode/bigcodebench-hard", split="v0.1.4")
          if r["task_id"] in ids]
    random.Random(seed).shuffle(ds)
    return ds[:n]


def make_client(model: str, a, budget, url: str):
    """A CLI client for a frontier model, or a local-model client when
    ``--server`` names a vLLM or Ollama server."""
    if url:
        return LocalTextClient(model=model, base_url=url, timeout=a.call_timeout)
    return ClaudeClient(model=model, effort=a.effort, budget=budget,
                        timeout=a.call_timeout)


def run_one_task(task, a, budget, rf, lock, seed):
    """One loop on one task. Returns the first and last quality of the loop.

    Every round is written to disk as it happens, so the rows themselves are of
    no further use here. Returning them would keep one loop's worth of source
    files alive in its future until the whole run finished, and with hundreds of
    task runs that adds up.
    """
    if a.watch.tripped:
        return None
    oracle = (EvalPlusOracle(task, timeout=a.oracle_timeout)
              if task.get("kind") in ("humanevalplus", "mbppplus")
              else BcbOracle(task, timeout=a.oracle_timeout))
    calls = []
    gen_c = make_client(a.generator, a, budget, a.gen_url)
    gen = CodeGenerator(gen_c, task, log=calls)
    ev_c = ev = None
    if a.mechanism == "testgate":
        ev = TestGate(oracle, public_share=a.public_share,
                      threshold=a.gate_threshold, log=calls)
    elif a.mechanism in ("gate", "inspector", "select"):
        ev_c = make_client(a.evaluator or a.generator, a, budget, a.eval_url or a.gen_url)
        ev = {"gate": CodeGate, "inspector": CodeInspector,
              "select": CodeSelector}[a.mechanism](ev_c, task, log=calls)

    rows = []

    def emit(**kw):
        row = {"task_id": task["task_id"], "seed": seed,
               "condition": a.condition, "mechanism": a.mechanism, **kw}
        rows.append(row)
        with lock:
            # the round and the calls behind it reach the disk together, so a
            # job cut off mid-loop keeps every finished round with its log
            rf.append_round(row)
            for c in calls:
                rf.append_call(c)
            calls.clear()
        return row

    use_fb = a.feedback == "public"
    prev = a.partial.get((task["task_id"], seed))
    if prev is not None:
        # continue from the file the loop last held, with its visible report
        # recomputed, since the report is what the generator is shown
        current, q, first = prev["code"], prev["q"], prev["round"] + 1
        if use_fb or a.mechanism == "testgate":
            _, report = oracle.score_split(current, a.public_share)
        else:
            report = None
    else:
        # Round 0: a first attempt, with no current solution to work from.
        try:
            current = gen.propose(None)
        except Exception as exc:                                  # noqa: BLE001
            emit(round=0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False,
                 trigger=0, note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
            a.watch.record(False)
            return (rows[0]["q_after"], rows[-1]["q_after"]) if rows else None
        if use_fb or a.mechanism == "testgate":
            q, report = oracle.score_split(current, a.public_share)
        else:
            sc = oracle.score(current); q, report = sc.q, None
        emit(round=0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1,
             public=(report or {}).get("passed"), public_total=(report or {}).get("total"),
             code=current)
        a.watch.record(((report or {}).get("passed") or 0) > 0 or q > 0)
        first = 1

    for t in range(first, a.rounds):
        q_before = q
        try:
            if a.mechanism == "inspector":
                instruction = ev.inspect(current)
                cand = gen.propose(current, instruction=instruction)
                applied, verdict, extra = cand, True, {"instruction": instruction}
            elif a.mechanism == "select":
                cands = [gen.propose(current) for _ in range(a.n_candidates)]
                pool = [current] + cands
                # pairwise against the incumbent, keep the best scorer
                best, best_score = 0, None
                for i in range(1, len(pool)):
                    sa, sb = ev.compare(pool[0], pool[i])
                    if best_score is None or sb > best_score:
                        if sb > sa:
                            best, best_score = i, sb
                applied = pool[best]
                verdict = best != 0
                extra = {"n_candidates": len(cands)}
            else:
                cand = gen.propose(current, report=report if use_fb else None)
                if a.mechanism == "none":
                    verdict = True
                else:
                    verdict = bool(ev(current, cand, q_before))
                applied, extra = cand, {}
        except BudgetExhausted:
            raise
        except Exception as exc:                              # noqa: BLE001
            emit(round=t, q_before=q_before, q_after=q_before, delta=0.0,
                 proposed=False, trigger=0,
                 note=f"{type(exc).__name__}: {exc}"[:300])
            continue

        if use_fb or a.mechanism == "testgate":
            q_new, rep_new = oracle.score_split(applied, a.public_share)
        else:
            sc = oracle.score(applied); q_new, rep_new = sc.q, None
        delta = q_new - q_before
        if verdict:
            current, q, report = applied, q_new, rep_new
        emit(round=t, q_before=q_before, q_after=q, delta=float(delta),
             proposed=True, trigger=int(bool(verdict)),
             public=(rep_new or {}).get("passed"),
             public_total=(rep_new or {}).get("total"),
             code=current, code_proposed=applied, **extra)

    return (rows[0]["q_after"], rows[-1]["q_after"]) if rows else None


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", default="sonnet")
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="none",
                   choices=["none", "gate", "inspector", "select", "testgate"])
    p.add_argument("--feedback", default="none", choices=["none", "public"],
                   help="show the generator the checks it is allowed to see. "
                        "Without it the loop is inert: a generator given only "
                        "the task and its own code redraws the same solution, "
                        "and 234 of 238 proposals changed the quality by zero.")
    p.add_argument("--public-share", type=float, default=0.4)
    p.add_argument("--gate-threshold", default="strict",
                   choices=["strict", "lenient"],
                   help="keep a change on MORE visible passes (strict) or on no "
                        "fewer (lenient). This is the alpha/beta dial.")
    p.add_argument("--effort", default="low")
    p.add_argument("--tasks", type=int, default=12)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--seeds", type=int, default=1,
                   help="number of seeds, run as seed-start .. seed-start+seeds-1")
    p.add_argument("--seed-start", type=int, default=0,
                   help="first seed; the seed is only a label of the loop, no random "
                        "state is drawn from it, so a seed gives the same kind of loop "
                        "in whatever block it is launched")
    p.add_argument("--n-candidates", type=int, default=3)
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--cap-usd", type=float, default=60.0)
    p.add_argument("--call-timeout", type=float, default=300.0)
    p.add_argument("--oracle-timeout", type=float, default=90.0)
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", default="code-loop")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--all-tasks", action="store_true",
                   help="ignore the first-attempt screen and use every scorable task")
    p.add_argument("--benchmark", default="bcb-hard",
                   choices=["bcb-hard", "humanevalplus", "mbppplus"])
    p.add_argument("--tasks-file", default=None,
                   help="JSON list of task ids to run, in place of --tasks")
    p.add_argument("--server", default=None,
                   help="a vLLM or Ollama server URL for a local generator; without "
                        "it the generator is a frontier model through the CLI")
    p.add_argument("--eval-server", default=None)
    p.add_argument("--resume", action="store_true",
                   help="skip every task and seed whose rounds are complete on disk")
    a = p.parse_args(argv)
    a.gen_url = resolve_url(a.server) if a.server else None
    a.eval_url = resolve_url(a.eval_server) if a.eval_server else None

    if a.benchmark == "bcb-hard":
        tasks = load_tasks(a.tasks, screened=not a.all_tasks)
        if a.tasks_file:
            ids = set(json.loads(Path(a.tasks_file).read_text()))
            from datasets import load_dataset
            tasks = [dict(r) for r in load_dataset("bigcode/bigcodebench-hard",
                                                    split="v0.1.4") if r["task_id"] in ids]
    else:
        tasks = load_evalplus(a.benchmark)
        if a.tasks_file:
            ids = set(json.loads(Path(a.tasks_file).read_text()))
            tasks = [t for t in tasks if t["task_id"] in ids]
        else:
            tasks = tasks[:a.tasks]
    budget = Budget(cap_usd=a.cap_usd)
    rf = RunFolder(a.issue, a.short, condition=a.condition, overwrite=a.overwrite,
                   resume=a.resume)
    done_pairs, a.partial = set(), {}
    if a.resume:
        # A loop whose rounds are all on disk is skipped. A loop cut short, or one
        # recorded to a smaller budget, continues from the file it last held, so
        # extending a family from 30 to 50 rounds keeps its first 30 rounds.
        last, held = {}, {}
        for r in rf.read_rounds():
            k = (r["task_id"], r["seed"])
            if k not in last or r["round"] > last[k]["round"]:
                last[k] = r
            if r.get("code") and (k not in held or r["round"] >= held[k][0]):
                held[k] = (r["round"], r["code"])
        done_pairs = {k for k, r in last.items() if r["round"] + 1 >= a.rounds}
        a.partial = {k: dict(round=r["round"], q=float(r["q_after"]), code=held[k][1])
                     for k, r in last.items() if k not in done_pairs and k in held}
    rf.write_config(generator=a.generator, evaluator=a.evaluator,
                    benchmark=a.benchmark, server=a.server, eval_server=a.eval_server,
                    backend=("vllm" if a.server else "claude-cli"), resumed=a.resume,
                    mechanism=a.mechanism, feedback=a.feedback,
                    public_share=a.public_share, gate_threshold=a.gate_threshold,
                    effort=a.effort, rounds=a.rounds,
                    seeds=a.seeds, seed_start=a.seed_start, n_tasks=len(tasks), cap_usd=a.cap_usd,
                    n_candidates=a.n_candidates,
                    task_ids=[t["task_id"] for t in tasks],
                    quality="fraction of the task's hidden tests that pass")
    lock = threading.Lock()
    t0 = time.time()
    a.watch = FirstAttemptWatch(baseline=first_attempt_baseline(rf) if a.resume else None)
    if a.watch.baseline is not None:
        print(f"{a.condition}: first attempts on disk pass at a share of "
              f"{a.watch.baseline:.2f}, the alarm is set at half of that", flush=True)
    jobs = [(t, s) for s in range(a.seed_start, a.seed_start + a.seeds) for t in tasks
            if (t["task_id"], s) not in done_pairs]
    print(f"{a.condition}: {len(jobs)} task-runs, {a.rounds} rounds, "
          f"cap ${a.cap_usd}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_one_task, t, a, budget, rf, lock, s): (t["task_id"], s)
                for t, s in jobs}
        for f in futs:
            pass
        for f in list(futs):
            try:
                seen = f.result()
            except BudgetExhausted as e:
                print(f"  BUDGET STOP: {e}", flush=True)
                break
            except Exception as e:                            # noqa: BLE001
                print(f"  {futs[f]} failed: {type(e).__name__}: {e}", flush=True)
                continue
            done += 1
            if seen:
                print(f"  [{done}/{len(jobs)}] {futs[f][0]} "
                      f"q {seen[0]:.2f} -> {seen[1]:.2f}  "
                      f"(${budget.spent_usd:.2f} spent)", flush=True)
            if a.watch.tripped:
                print(f"  FIRST ATTEMPTS COLLAPSED, stopping this scenario: "
                      f"{a.watch.tripped}", flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    rf.write_summary({"spent_usd": round(budget.spent_usd, 4),
                      "calls": budget.calls, "wall_s": round(time.time() - t0, 1),
                      "stopped_early": a.watch.tripped})
    if a.watch.tripped:
        print(f"\n{a.condition}: STOPPED EARLY, {a.watch.tripped}", flush=True)
        return 3
    print(f"\n{a.condition}: ${budget.spent_usd:.2f} over {budget.calls} calls, "
          f"{time.time()-t0:.0f}s -> {rf.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
