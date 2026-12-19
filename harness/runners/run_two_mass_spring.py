"""Runner for the two-mass spring drive family.

The same loop, record and resume as ``run_control.py`` for cart-pole,
with the plant and the roles of ``control.twomass``. Kept in its own file so the
runners of the other controller families are untouched. Every row carries the
fields the paper's loader reads (``seed``, ``round``, ``q_after``, ``trigger``,
``mechanism``, ``k_after``, ``start``), so ``data.control_arm`` loads a condition
as it loads a cart-pole one.

    python harness/runners/run_two_mass_spring.py --family two-mass-spring --condition gate-9b-9b \
        --generator qwen3.5:9b --evaluator qwen3.5:9b --mechanism gate \
        --evidence response --seeds 20 --rounds 100 \
        --server http://127.0.0.1:8000 --eval-server http://127.0.0.1:8000 \
        --parallel 20 --resume

The 4B in a gate or inspector condition's name is the evaluator, the generator
being the 9B; in a no-evaluator or simulation-based condition it is the
generator. ``--parallel`` runs whole seeds at once, never rounds within a seed.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.models.clients import control_client, resolve_url  # noqa: E402
from harness.benchmarks.control import twomass  # noqa: E402
from harness.core.mechanisms import run_loop  # noqa: E402
from harness.core.record import RunFolder, call_row  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True,
                   help="under --mechanism inspector this is the fixer")
    p.add_argument("--evaluator", default=None)
    p.add_argument("--mechanism", default="gate",
                   choices=["gate", "inspector", "none", "simgate"])
    p.add_argument("--sim-criterion", default="full", choices=["full", "narrow"])
    p.add_argument("--evidence", default="response",
                   choices=["gains", "response", "response_only"])
    p.add_argument("--max-factor", type=float, default=None,
                   help="step bound of the fixer, clamped by the harness")
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--rounds", type=int, default=100)
    p.add_argument("--start", default=None, help='e.g. "0.5,1,0.05,0.3,0.01"')
    p.add_argument("--gen-temp", type=float, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--server", required=True)
    p.add_argument("--eval-server", default=None)
    p.add_argument("--parallel", type=int, default=20)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.overwrite and a.resume:
        print("--overwrite and --resume are mutually exclusive")
        return 2
    plant = twomass.two_mass()
    oracle = twomass.TwoMassOracle(plant)
    oracle_lock = threading.Lock()
    start = (tuple(float(x) for x in a.start.split(",")) if a.start
             else tuple(twomass.TWOMASS_START))
    url = resolve_url(a.server)
    eval_url = resolve_url(a.eval_server) if a.eval_server else url

    rf = RunFolder(a.issue, a.short, condition=a.condition,
                   overwrite=a.overwrite, resume=a.resume)
    last_by_seed, resume_notes = ({}, [])
    if a.resume:
        last_by_seed, resume_notes = rf.resume_state()
        for note in resume_notes:
            print(f"  resume: {note}", flush=True)

    rf.write_config(
        task=plant.name, optimal_gain=plant.optimal_gain().tolist(),
        optimal_cost=plant.optimal_cost(), dt=twomass.DT,
        generator=a.generator, evaluator=a.evaluator, mechanism=a.mechanism,
        evidence=a.evidence, seeds=a.seeds, rounds=a.rounds, start=list(start),
        q_0=oracle.score(start), sim_criterion=a.sim_criterion,
        sim_refs={"settle_s": twomass.TwoMassSimGate.SETTLE_REF,
                  "overshoot_cm": twomass.TwoMassSimGate.OVERSHOOT_REF,
                  "peak_force": twomass.TwoMassSimGate.FORCE_REF},
        move={"move_m": twomass.MOVE_M, "push_n": twomass.PUSH_N,
              "band_m": twomass.BAND_M, "horizon_steps": twomass.HORIZON},
        gen_temperature=(a.gen_temp if a.gen_temp is not None
                         else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None
                          else "model default (none sent)"),
        think=False, server=a.server, eval_server=a.eval_server,
        gen_url=url, eval_url=eval_url, parallel=a.parallel,
        resumed=bool(a.resume),
        resume_from={str(k): v.get("round") for k, v in last_by_seed.items()},
        resume_notes=resume_notes,
        inspector=(a.evaluator if a.mechanism == "inspector" else None),
        fixer=(a.generator if a.mechanism == "inspector" else None),
        bounded_inspector=(a.mechanism == "inspector"),
        magnitudes=(list(twomass.MAGNITUDES) if a.mechanism == "inspector" else None),
        max_factor=a.max_factor, scenario=twomass.SCENARIO,
        argv=" ".join(sys.argv[1:]))

    def build_worker(seed: int):
        calls: list = []
        gen_client = control_client(a.generator, url, temperature=a.gen_temp,
                                    think=False, retries=3)
        gen = twomass.TwoMassGenerator(gen_client, start=tuple(start), log=calls,
                                 max_factor=a.max_factor)
        evaluator = None
        if a.mechanism == "simgate":
            evaluator = twomass.TwoMassSimGate(plant, criterion=a.sim_criterion, log=calls)
        elif a.evaluator:
            ev_client = control_client(a.evaluator, eval_url,
                                       temperature=a.eval_temp, think=False,
                                       retries=3)
            if a.mechanism == "inspector":
                evaluator = twomass.TwoMassInspector(ev_client, plant,
                                               evidence=a.evidence, log=calls)
            else:
                evaluator = twomass.TwoMassEvaluator(ev_client, plant,
                                               evidence=a.evidence, log=calls)
        return gen, evaluator, calls

    class ThreadSafeOracle:
        def score(self, payload):
            with oracle_lock:
                return oracle.score(payload)

    safe_oracle = ThreadSafeOracle()
    t0 = time.time()
    failures: list = []

    def run_seed(seed: int):
        gen, evaluator, calls = build_worker(seed)
        prev = last_by_seed.get(seed, last_by_seed.get(str(seed)))
        start_round, initial = 0, None
        if prev is not None:
            start_round = int(prev["round"]) + 1
            if prev.get("k_after") is None:
                start_round = 0
            else:
                initial = tuple(float(x) for x in prev["k_after"])
                print(f"  seed {seed}: resuming at round {start_round} from "
                      f"k={initial}", flush=True)
        if start_round >= a.rounds:
            print(f"  seed {seed}: already complete", flush=True)
            return None

        def on_round(r, gen=gen):
            row = {**r.proposal_row(), "start": list(start)}
            if a.max_factor and r.trigger:
                row["k_raw"] = gen.last_raw
                row["clamped"] = gen.last_clamped
            rf.append_round(row)
            if r.proposed:
                rf.append_proposal(row)
            for c in calls:
                rf.append_call(call_row(seed=seed, round=r.round,
                                        condition=a.condition, **c))
            calls.clear()

        try:
            mech = "gate" if a.mechanism == "simgate" else a.mechanism
            return run_loop(gen, evaluator, safe_oracle, mechanism=mech,
                            n_rounds=a.rounds, seed=seed, condition=a.condition,
                            model=a.generator,
                            rng=np.random.default_rng(1000 + seed),
                            on_round=on_round, start_round=start_round,
                            initial_payload=initial)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"seed {seed}: {type(exc).__name__}: {exc}")
            print(f"  seed {seed} failed: {type(exc).__name__}: {exc}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
        for seed, run in zip(range(a.seeds), pool.map(run_seed, range(a.seeds))):
            if run is not None:
                print(f"  seed {seed} -> settled {run.settled_mean():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    rounds = rf.read_rounds()
    per_seed: dict = {}
    for r in rounds:
        per_seed.setdefault(int(r["seed"]), []).append(r)
    summary = {
        "condition": a.condition, "generator": a.generator,
        "evaluator": a.evaluator, "mechanism": a.mechanism,
        "start": list(start), "q_0": oracle.score(start),
        "rounds_target": a.rounds,
        "rounds_per_seed": {str(s): len(v) for s, v in sorted(per_seed.items())},
        "final_q_per_seed": {str(s): float(max(v, key=lambda r: r["round"])["q_after"])
                             for s, v in sorted(per_seed.items())},
        "no_proposal_rows": sum(1 for r in rounds if r.get("no_proposal")),
        "no_verdict_rows": sum(1 for r in rounds if r.get("no_verdict")),
        "no_change_rows": sum(1 for r in rounds if r.get("no_change")),
        "failures": failures, "wall_s": round(time.time() - t0, 1),
    }
    rf.write_summary(summary)
    rf.write_readme(f"# {a.short}, scenario `{a.condition}`\n\n"
                    f"```\n{json.dumps(summary, indent=1)[:2000]}\n```\n")
    print(f"\n{a.condition}: {summary['wall_s']}s -> {rf.path}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
