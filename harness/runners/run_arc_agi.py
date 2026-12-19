"""The runner for the ARC-AGI loops.

    python harness/runners/run_arc_agi.py --family arc-agi --condition gate-9b-9b \
        --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate \
        --tasks-file harness/benchmarks/arc_agi/tasks_all.json --seeds 20 --rounds 60 \
        --server http://127.0.0.1:8000 --parallel 32

One loop per task and seed, whole loops in parallel and never rounds within a
loop. Every round is appended to ``rounds.jsonl`` with the grid the loop holds
after it, so the paper's loader needs no re-run, and ``--resume`` skips every
task and seed whose rounds are complete on disk.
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
from harness.models.vllm_client import VLLMClient  # noqa: E402
from harness.models.ollama import OllamaClient  # noqa: E402
from harness.benchmarks.arc_agi.roles import (  # noqa: E402
    ArcGate, ArcGenerator, ArcInspector, ArcOracle, load_task, task_ids)
from harness.core.record import RunFolder, call_row  # noqa: E402

ARC_NUM_CTX, ARC_NUM_PREDICT = 32_768, 4_096


def make_client(model: str, url: str, temperature, think: bool):
    if backend_for(url) == "vllm":
        return VLLMClient(base_url=url, model=model, num_ctx=ARC_NUM_CTX,
                          temperature=temperature, num_predict=ARC_NUM_PREDICT,
                          think=think, timeout=900.0)
    return OllamaClient(base_url=url, model=model, num_ctx=ARC_NUM_CTX,
                        temperature=temperature, num_predict=ARC_NUM_PREDICT,
                        think=think, keep_alive="30m")


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True)
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="none", choices=["none", "gate", "inspector"])
    p.add_argument("--tasks-file", default=None,
                   help="JSON list of task ids; without it, --n-tasks in sorted order")
    p.add_argument("--n-tasks", type=int, default=120)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--gen-temp", type=float, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--server", required=True)
    p.add_argument("--eval-server", default=None)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    url = resolve_url(a.server)
    eval_url = resolve_url(a.eval_server) if a.eval_server else url
    ids = (json.loads(Path(a.tasks_file).read_text()) if a.tasks_file
           else task_ids()[:a.n_tasks])
    rf = RunFolder(a.issue, a.short, condition=a.condition,
                   overwrite=a.overwrite, resume=a.resume)
    # Resume: a loop with every round on disk is skipped, and a loop cut short
    # continues from the grid its last recorded round left, so a job that hits
    # its time limit loses at most the round in flight.
    done_pairs, partial = set(), {}
    if a.resume:
        rf.repair("rounds.jsonl")
        for r in rf.read_rounds():
            k = (r["task_id"], r["seed"])
            if k not in partial or r["round"] > partial[k]["round"]:
                partial[k] = r
        done_pairs = {k for k, r in partial.items() if r["round"] + 1 >= a.rounds}
        partial = {k: r for k, r in partial.items() if k not in done_pairs}
    rf.write_config(
        task="arc-agi-1 evaluation", generator=a.generator, evaluator=a.evaluator,
        mechanism=a.mechanism, seeds=a.seeds, rounds=a.rounds, task_ids=ids,
        n_tasks=len(ids), gen_temperature=(a.gen_temp if a.gen_temp is not None
                                           else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None
                          else "model default (none sent)"),
        think=False, server=a.server, eval_server=a.eval_server,
        gen_url=url, eval_url=eval_url, num_ctx=ARC_NUM_CTX,
        num_predict=ARC_NUM_PREDICT, parallel=a.parallel, resumed=bool(a.resume),
        quality="share of cells matching the hidden test output over the larger area",
        trigger_meaning=("A=1 when a repair was applied" if a.mechanism == "inspector"
                         else "A=1 when the change was applied"),
        argv=" ".join(sys.argv[1:]))
    lock = threading.Lock()
    t0 = time.time()
    failures: list = []

    def run_pair(task_id: str, seed: int):
        task = load_task(task_id)
        prev = partial.get((task_id, seed))
        oracle = ArcOracle(task)
        calls: list = []
        gen = ArcGenerator(make_client(a.generator, url, a.gen_temp, False),
                           task, oracle, log=calls)
        ev = None
        if a.mechanism != "none":
            ev_client = make_client(a.evaluator, eval_url, a.eval_temp, False)
            ev = (ArcInspector if a.mechanism == "inspector" else ArcGate)(
                ev_client, task, oracle, log=calls)

        def emit(round_no: int, **kw):
            row = {"task_id": task_id, "seed": seed, "round": round_no,
                   "condition": a.condition, "mechanism": a.mechanism,
                   "model": a.generator, **kw}
            if "delta" in row:
                row.setdefault("improving", bool(row["delta"] > 0))
            with lock:
                rf.append_round(row)
                if row.get("proposed"):
                    rf.append_proposal(row)
                for c in calls:
                    rf.append_call(call_row(seed=seed, round=round_no,
                                            condition=a.condition,
                                            task_id=task_id, **c))
                calls.clear()

        if prev is not None and prev.get("grid"):
            current, q, first = prev["grid"], float(prev["q_after"]), int(prev["round"]) + 1
        else:
            try:
                current = gen.propose(None)
            except Exception as exc:  # noqa: BLE001
                emit(0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False, trigger=0,
                     grid=None, note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
                return
            q = oracle.score(current)
            emit(0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1, grid=current)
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
                             trigger=0, grid=current, **extra)
                        continue
                    cand = gen.propose(current, instruction=instruction)
                    verdict = True
                else:
                    cand = gen.propose(current)
                    verdict = True if a.mechanism == "none" else bool(ev(current, cand, q_before))
            except Exception as exc:  # noqa: BLE001
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0,
                     grid=current, note=f"{type(exc).__name__}: {exc}"[:300], **extra)
                continue
            q_new = oracle.score(cand)
            if verdict:
                current, q = cand, q_new
            emit(t, q_before=q_before, q_after=q, delta=float(q_new - q_before),
                 proposed=True, trigger=int(bool(verdict)), grid=current,
                 grid_proposed=cand, **extra)

    jobs = [(tid, s) for s in range(a.seeds) for tid in ids if (tid, s) not in done_pairs]
    print(f"{a.condition}: {len(jobs)} loops of {a.rounds} rounds "
          f"({len(done_pairs)} complete on disk, {len(partial)} continued)", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        futs = {ex.submit(run_pair, tid, s): (tid, s) for tid, s in jobs}
        for f in futs:
            try:
                f.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{futs[f]}: {type(exc).__name__}: {exc}")
                print(f"  {futs[f]} failed: {exc}", flush=True)
            done += 1
            if done % 20 == 0:
                print(f"  [{done}/{len(jobs)}] {time.time() - t0:.0f}s", flush=True)
    rows = rf.read_rounds()
    by_round: dict = {}
    for r in rows:
        by_round.setdefault(r["round"], []).append(float(r["q_after"]))
    mean_q = {str(k): round(sum(v) / len(v), 4) for k, v in sorted(by_round.items())}
    summary = {"condition": a.condition, "n_rows": len(rows), "n_loops": len(jobs),
               "failures": failures, "mean_q_by_round": mean_q,
               "wall_s": round(time.time() - t0, 1)}
    rf.write_summary(summary)
    rf.write_readme(f"# {a.short}, scenario `{a.condition}`\n\n"
                    f"```\n{json.dumps(summary, indent=1)[:3000]}\n```\n")
    print(f"\n{a.condition}: {len(rows)} rows, {len(failures)} failures, "
          f"{summary['wall_s']}s -> {rf.path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
