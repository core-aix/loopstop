"""The runner for the MLAgentBench loops with a bounded artifact (the second
design, see harness/benchmarks/mlagentbench/slim.py).

    python harness/runners/run_mlagentbench.py --family mlagentbench-kaggle-tabular --task both \
        --condition valgate-9b --generator qwen3.5:9b --mechanism valgate \
        --seeds 10 --rounds 100 --server http://127.0.0.1:8000 --parallel 10

One loop per task and seed. The artifact is the editable section of the
benchmark's starter script; the scaffold around it is fixed. The true quality
is the score of the composed script's predictions on the hidden rows, which no
role sees. Rows carry the composed script under ``code``, so the paper's code
loader reads them, and the section under ``section``. The mechanisms, the
guards and ``--resume`` are those of run_mlagentbench_whole.py.
"""
from __future__ import annotations

import os
import sys
from typing import Optional
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.runners import run_mlagentbench_whole as base  # noqa: E402
from harness.core.record import RunFolder, call_row  # noqa: E402
from harness.benchmarks.mlagentbench import roles as R  # noqa: E402
from harness.benchmarks.mlagentbench import sandbox, slim, tasks  # noqa: E402


class FakeClient(base.FakeClient):
    """Returns the benchmark's own fill of the section, accepts everything, and
    names one problem."""
    def chat(self, system, user):
        return self._reply("```python\n" + slim.starter_section(self.task["name"], filled=True) + "\n```")


def make_client(model, url, temperature, think, task):
    if url == "fake":
        return FakeClient(task)
    return base.make_client(model, url, temperature, think, task)


def stop_error(exc: Exception) -> bool:
    """The Claude quota is out or the run's own spend cap is reached: the process stops
    instead of logging a voided round per loop, at the generator's call and at the
    evaluator's."""
    msg = str(exc)
    # "CLI error:" is the CLI refusing the call before any model ran
    return (type(exc).__name__ in ("BudgetExhausted", "ModelDrift") or "session limit" in msg
            or "hit your" in msg or "usage limit" in msg or "CLI error:" in msg
            or "subscription" in msg or "logged in" in msg)


PYTHON = sys.executable
GPUS: list = []
#: Whether the generator is shown what its last rejected proposal printed. The paper's
#: four tabular tasks ran without this feedback (--no-rejected-feedback, or
#: MLAB_REJECTED_FEEDBACK=0, reproduces them), its two image tasks with it (the default).
REJECTED_FEEDBACK = os.environ.get("MLAB_REJECTED_FEEDBACK", "1") != "0"


def gpu_env(k: int) -> dict:
    """The GPU a loop's scripts run on, round-robin over --gpus."""
    return {"CUDA_VISIBLE_DEVICES": GPUS[k % len(GPUS)]} if GPUS else {}


def canary(names) -> int:
    ok = True
    for n in names:
        t = tasks.task_files(n)
        vis, hid, a, b = tasks.files_for(n, 0)
        r = sandbox.run_script(slim.compose(n, slim.starter_section(n, filled=True)), files={**vis, **hid},
                               val_label=t["val_line"], timeout=t.get("timeout", 240), links=tasks.links_for(n, 0),
                               gpu=bool(t.get("gpu")), python=PYTHON, env=gpu_env(0))
        q = tasks.quality(n, r["submission"], a, b)
        print(f"canary {n}: ran={r['ok']} val={r['val']} quality={q:.3f} error={r['error']}", flush=True)
        ok = ok and r["ok"] and q > 0.0
    print("SCORER_CANARY_OK" if ok else "SCORER_CANARY_FAILED", flush=True)
    return 0 if ok else 1


def main(argv=None) -> int:
    a = base.parse_args(argv)
    a.no_rejected_feedback = a.no_rejected_feedback or not REJECTED_FEEDBACK
    global PYTHON, GPUS
    PYTHON = a.python or sys.executable
    GPUS = [g.strip() for g in a.gpus.split(",") if g.strip()] if a.gpus else []
    names = (["house-price", "spaceship-titanic"] if a.task == "both"
             else ["fathomnet", "identify-contrails"] if a.task == "images"
             else ["house-price", "spaceship-titanic", "feedback", "parkinsons-disease"] if a.task == "tabular"
             else list(tasks.TASKS) if a.task == "all" else [a.task])
    if not a.skip_canary and canary(names) != 0:
        return 2
    if a.seeds <= 0:
        return 0
    url = a.server if a.server in ("fake", "claude") else base.resolve_url(a.server)
    eval_url = (a.eval_server if a.eval_server in ("fake", "claude") else base.resolve_url(a.eval_server)) if a.eval_server else url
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
            if r.get("section") and (k not in held or r["round"] > held[k][0]):
                held[k] = (r["round"], r["section"])
            if r["round"] == 0:
                n0 += 1
                ok += int(bool(r.get("code")) and float(r.get("q_after", 0)) > 0)
        done_pairs = {k for k, r in partial.items() if r["round"] + 1 >= a.rounds}
        partial = {k: r for k, r in partial.items() if k not in done_pairs}
        baseline = ok / n0 if n0 >= 12 else None
    watch = base.FirstAttemptWatch(baseline=baseline)
    harness = base.HarnessWatch()
    rf.write_config(
        task="MLAgentBench tabular tasks (house-price, spaceship-titanic), the editable section of the starter as the artifact",
        generator=a.generator, evaluator=a.evaluator, mechanism=a.mechanism, seeds=a.seeds,
        rounds=a.rounds, task_ids=names, n_tasks=len(names), hidden_share=tasks.HIDDEN_SHARE,
        gen_temperature=(a.gen_temp if a.gen_temp is not None else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None else "model default (none sent)"),
        think=a.think, server=a.server, eval_server=a.eval_server, gen_url=url, eval_url=eval_url,
        num_ctx=base.NUM_CTX, num_predict=base.NUM_PREDICT, parallel=a.parallel, resumed=bool(a.resume),
        rejected_feedback=not a.no_rejected_feedback,
        quality=("accuracy on the hidden rows for spaceship-titanic; one minus the remaining share "
                 "of the median predictor's absolute error on the hidden rows for house-price"),
        artifact="the editable section of the benchmark's starter script (mlagentbench/slim.py); the scaffold is fixed",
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
        visible, hidden, answers, b = tasks.files_for(name, seed)
        links = tasks.links_for(name, seed)
        # the four scenario processes share the GPUs, so the assignment counts the
        # scenario in: seed 0 of the four mechanisms takes GPUs 0, 1, 0, 1, and so on,
        # which puts the same number of scripts on each GPU (seeds alone gave one
        # GPU twice the other's load)
        mech = ["none", "valgate", "gate", "inspector"].index(a.mechanism)
        env = gpu_env((seed * len(names) + names.index(name)) * 4 + mech)
        prev = partial.get((name, seed))
        calls: list = []
        gen = slim.SectionGenerator(make_client(a.generator, url, a.gen_temp, a.think in ("generator", "both"), task), task, log=calls)
        ev = None
        if a.mechanism in ("gate", "inspector"):
            ev_client = make_client(a.evaluator or a.generator, eval_url, a.eval_temp, a.think in ("evaluator", "both"), task)
            ev = (slim.SectionInspector if a.mechanism == "inspector" else slim.SectionGate)(ev_client, task, log=calls)

        def execute(section: str):
            code = slim.compose(name, section)
            r = sandbox.run_script(code, files={**visible, **hidden}, val_label=task["val_line"],
                                   timeout=task.get("timeout", a.script_timeout), links=links,
                                   gpu=bool(task.get("gpu")), python=PYTHON, env=env)
            q = tasks.quality(name, r["submission"], answers, b)
            return q, {k: r[k] for k in ("ok", "val", "error", "stdout")}, code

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

        def slimrep(rep):
            return {"ok": rep["ok"], "val": rep["val"], "error": rep["error"]}

        if prev is not None and (name, seed) in held:
            current = held[(name, seed)][1]
            q, report, code = execute(current)
            first = int(prev["round"]) + 1
        else:
            try:
                current = gen.propose(None)
            except Exception as exc:                            # noqa: BLE001
                if stop_error(exc):
                    print(f"QUOTA_EXHAUSTED at the first attempt of {name} seed {seed}: {exc}", flush=True)
                    watch.tripped = True
                    return
                emit(0, q_before=0.0, q_after=0.0, delta=0.0, proposed=False, trigger=0, code=None,
                     section=None, note=f"first attempt failed: {type(exc).__name__}: {exc}"[:300])
                watch.record(False)
                return
            q, report, code = execute(current)
            emit(0, q_before=0.0, q_after=q, delta=q, proposed=True, trigger=1, code=code, section=current,
                 val=report["val"], report=slimrep(report))
            watch.record(report["ok"] and q > 0.0)
            first = 1
        previous: Optional[str] = None     # what the last rejected proposal's run printed
        for t in range(first, a.rounds):
            q_before = q
            extra: dict = {}
            try:
                if a.mechanism == "inspector":
                    instruction = ev.inspect(current, report)
                    extra["instruction"] = instruction
                    if instruction is None:
                        emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0,
                             code=None, section=None, val=report["val"], report=slimrep(report), **extra)
                        continue
                    cand = gen.propose(current, report, instruction=instruction, previous=previous)
                else:
                    cand = gen.propose(current, report, previous=previous)
            except Exception as exc:                            # noqa: BLE001
                if stop_error(exc):
                    # the Claude quota is out: stop the whole process instead of logging a
                    # voided round per loop until the budget resets (a thousand such rows
                    # once had to be stripped before the loops could resume)
                    print(f"QUOTA_EXHAUSTED at round {t} of {name} seed {seed}: {exc}", flush=True)
                    watch.tripped = True
                    return
                harness.record(None, None, cut=isinstance(exc, R.TruncatedReply))
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0, code=None,
                     section=None, val=report["val"], report=slimrep(report),
                     note=f"{type(exc).__name__}: {exc}"[:300], **extra)
                continue
            q_new, cand_report, cand_code = execute(cand)
            harness.record(cand, cand_report.get("error"))
            try:
                if a.mechanism in ("none", "inspector"):
                    verdict = True
                elif a.mechanism == "valgate":
                    verdict = R.validation_gate(task, report, cand_report)
                else:
                    verdict = bool(ev(current, report, cand, cand_report))
            except Exception as exc:                            # noqa: BLE001
                if stop_error(exc):
                    print(f"QUOTA_EXHAUSTED at the evaluator of round {t} of {name} seed {seed}: {exc}", flush=True)
                    watch.tripped = True
                    return
                emit(t, q_before=q_before, q_after=q, delta=0.0, proposed=False, trigger=0, code=None,
                     section=None, val=report["val"], report=slimrep(report),
                     note=f"evaluator failed: {type(exc).__name__}: {exc}"[:300], **extra)
                continue
            if verdict:
                current, q, report, code = cand, q_new, cand_report, cand_code
                previous = None
            elif not a.no_rejected_feedback:
                previous = ("What it printed when run:\n" + R.format_report(cand_report, task)).strip()
            emit(t, q_before=q_before, q_after=q, delta=float(q_new - q_before), proposed=True,
                 trigger=int(bool(verdict)), code=(code if verdict else None), section=(current if verdict else None),
                 val=report["val"], report=slimrep(report), val_proposed=cand_report["val"],
                 report_proposed=slimrep(cand_report), section_proposed=cand, **extra)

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
