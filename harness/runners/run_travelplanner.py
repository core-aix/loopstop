"""The runner for the TravelPlanner loops.

    python harness/runners/run_travelplanner.py --family travelplanner --condition none-9b \
        --generator qwen3.5:9b --mechanism none --n-tasks 36 --seeds 1 --rounds 12 \
        --server http://127.0.0.1:8000 --parallel 24

One loop per query and seed, whole loops in parallel and never rounds within a
loop. The artifact is the plan, a list of day dicts in the benchmark's format,
and the quality is the share of the query's constraints the plan passes under
the benchmark's own checker, which no role sees. Every round is appended to
``rounds.jsonl`` with the plan the loop holds after it, ``--resume`` skips every
query and seed whose rounds are complete on disk, and a loop cut short continues
from its last recorded plan.

Two guards keep a broken pipeline from spending GPU hours: the checker's canary
(the benchmark's annotated plans must pass) runs before anything else, and the
condition stops itself once twelve first attempts are in and fewer than a fifth
of them score above zero.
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
from harness.core.record import RunFolder, call_row  # noqa: E402
from harness.benchmarks.travelplanner import checker  # noqa: E402
from harness.benchmarks.travelplanner.roles import (  # noqa: E402
    TravelGate, TravelGenerator, TravelInspector, plan_text)

NUM_CTX, NUM_PREDICT = 32_768, 4_096


def make_client(model: str, url: str, temperature, think: bool):
    if backend_for(url) == "vllm":
        return VLLMClient(base_url=url, model=model, num_ctx=NUM_CTX,
                          temperature=temperature, num_predict=NUM_PREDICT,
                          think=think, timeout=900.0)
    return OllamaClient(base_url=url, model=model, num_ctx=NUM_CTX,
                        temperature=temperature, num_predict=NUM_PREDICT,
                        think=think, keep_alive="30m")


class FirstAttemptWatch:
    """Stops a condition once ``n`` first attempts are in and fewer than a fifth
    of them score above zero, or fewer than half the share already on disk."""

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
                self.tripped = (f"{sum(self.seen)} of {len(self.seen)} first attempts score "
                                f"above zero" + (f", against a share of {self.baseline:.2f} on "
                                                 f"disk" if self.baseline is not None else ""))


def select_queries(n_tasks: int, tasks_file):
    qs = checker.load_queries("validation")
    if tasks_file:
        ids = set(json.loads(Path(tasks_file).read_text()))
        return [q for q in qs if q["task_id"] in ids]
    # the same number of queries at every trip length, in the split's order,
    # so a pilot sees three-, five- and seven-day trips alike
    by = {}
    for q in qs:
        by.setdefault(q["days"], []).append(q)
    per = max(1, n_tasks // len(by))
    out = [q for d in sorted(by) for q in by[d][:per]]
    return out[:n_tasks]


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True)
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="none", choices=["none", "gate", "inspector"])
    p.add_argument("--tasks-file", default=None, help="JSON list of task ids")
    p.add_argument("--n-tasks", type=int, default=36)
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
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if not a.skip_canary and checker.canary() != 0:
        return 2
    url = resolve_url(a.server)
    eval_url = resolve_url(a.eval_server) if a.eval_server else url
    queries = select_queries(a.n_tasks, a.tasks_file)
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
                ok += int((r.get("q_after") or 0) > 0)
        done_pairs = {k for k, r in partial.items() if r["round"] + 1 >= a.rounds}
        partial = {k: r for k, r in partial.items() if k not in done_pairs}
        baseline = ok / n0 if n0 >= 12 else None
    watch = FirstAttemptWatch(baseline=baseline)
    rf.write_config(
        task="TravelPlanner validation, sole planning", generator=a.generator,
        evaluator=a.evaluator, mechanism=a.mechanism, seeds=a.seeds, seed_start=a.seed_start, rounds=a.rounds,
        task_ids=[q["task_id"] for q in queries], n_tasks=len(queries),
        gen_temperature=(a.gen_temp if a.gen_temp is not None else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None else "model default (none sent)"),
        think=False, server=a.server, eval_server=a.eval_server, gen_url=url,
        eval_url=eval_url, num_ctx=NUM_CTX, num_predict=NUM_PREDICT, parallel=a.parallel,
        resumed=bool(a.resume),
        quality="share of the query's commonsense and hard constraints that the plan passes",
        trigger_meaning=("A=1 when a repair was applied" if a.mechanism == "inspector"
                         else "A=1 when the change was applied"),
        argv=" ".join(sys.argv[1:]))
    lock = threading.Lock()
    t0 = time.time()
    failures: list = []

    def run_pair(query: dict, seed: int):
        if watch.tripped:
            return
        task_id = query["task_id"]
        prev = partial.get((task_id, seed))
        calls: list = []
        gen = TravelGenerator(make_client(a.generator, url, a.gen_temp, False), query, log=calls)
        ev = None
        if a.mechanism != "none":
            ev_client = make_client(a.evaluator or a.generator, eval_url, a.eval_temp, False)
            ev = (TravelInspector if a.mechanism == "inspector" else TravelGate)(
                ev_client, query, log=calls)

        def emit(round_no: int, **kw):
            row = {"task_id": task_id, "seed": seed, "round": round_no,
                   "condition": a.condition, "mechanism": a.mechanism,
                   "model": a.generator, "days": query["days"], "level": query["level"], **kw}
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

        def quality(plan):
            s = checker.score(query, plan)
            return s.q, s.passed, s.total, s.failures

        if prev is not None and prev.get("plan"):
            current, q, first = prev["plan"], float(prev["q_after"]), int(prev["round"]) + 1
        else:
            try:
                current = gen.propose(None)
            except Exception as exc:                            # noqa: BLE001
                emit(0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False, trigger=0,
                     plan=None, note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
                watch.record(False)
                return
            q, passed, total, failed = quality(current)
            emit(0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1, plan=current,
                 passed=passed, total=total, failed=failed)
            watch.record(q > 0)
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
                             trigger=0, plan=current, **extra)
                        continue
                    cand = gen.propose(current, instruction=instruction)
                    verdict = True
                else:
                    cand = gen.propose(current)
                    verdict = True if a.mechanism == "none" else bool(ev(current, cand, q_before))
            except Exception as exc:                            # noqa: BLE001
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0,
                     plan=current, note=f"{type(exc).__name__}: {exc}"[:300], **extra)
                continue
            q_new, passed, total, failed = quality(cand)
            if verdict:
                current, q = cand, q_new
            emit(t, q_before=q_before, q_after=q, delta=float(q_new - q_before), proposed=True,
                 trigger=int(bool(verdict)), plan=current, plan_proposed=cand,
                 passed=passed, total=total, failed=failed, **extra)

    jobs = [(q, s) for s in range(a.seed_start, a.seed_start + a.seeds) for q in queries
            if (q["task_id"], s) not in done_pairs]
    print(f"{a.condition}: {len(jobs)} loops of {a.rounds} rounds "
          f"({len(done_pairs)} complete on disk, {len(partial)} continued)", flush=True)
    if baseline is not None:
        print(f"{a.condition}: first attempts on disk score above zero at a share of "
              f"{baseline:.2f}, the alarm is set at half of that", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_pair, q, s): (q["task_id"], s) for q, s in jobs}
        for f in futs:
            try:
                f.result()
            except Exception as exc:                            # noqa: BLE001
                failures.append(f"{futs[f]}: {type(exc).__name__}: {exc}")
                print(f"  {futs[f]} failed: {exc}", flush=True)
            done += 1
            if done % 10 == 0:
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
