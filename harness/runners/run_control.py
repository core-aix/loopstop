"""The one runner every control-problem experiment uses.

Every controller family parameterizes this instead of writing its own
loop, so scenarios stay comparable across family folders. Writes a result folder
per scenario in the layout of ``harness/core/record.py``.

    python harness/runners/run_control.py \
        --family cruise-control --condition gate-4b-4b \
        --generator qwen3.5:4b --evaluator qwen3.5:4b --seeds 2 --rounds 150 \
        --server local1 --parallel 2

Both roles are LLMs. Thinking is off unless ``--care-think`` is given, an
added-care variant that the paper does not use.

Parallelism
-----------
``--parallel`` runs whole seeds at once and never rounds within a seed, since
round ``t+1`` proposes from the setting round ``t`` left. Each worker builds its
**own** generator, evaluator, client and call log: a shared log interleaves the
seeds and destroys the call-to-seed association, which is what makes a scenario
auditable. Appends to the result folder are locked, so two workers cannot tear a
JSONL line.

Checkpointing
-------------
Every round is flushed to ``rounds.jsonl`` and ``proposals.jsonl`` as it
completes, carrying ``k_after``, the setting the loop holds once the round is
applied. ``--resume`` reads the highest recorded round per seed, restores the
setting from its ``k_after`` and continues from the next index. A seed with no
rows starts fresh. An unparseable final line is dropped and the resume is logged.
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

from harness.models.clients import control_client, release, resolve_url  # noqa: E402
from harness.benchmarks.control import vector_agents  # noqa: E402
from harness.benchmarks.control.llm_agents import (  # noqa: E402
    MAGNITUDES, THEORY, HillEvaluator, HillGenerator, HillInspector, HillOracle,
    SimGate)
from harness.benchmarks.control.plant import cartpole, hill_cruise  # noqa: E402
from harness.core.curves import estimate_curves, fit_kappa_sigma, predict_qstar  # noqa: E402
from harness.core.mechanisms import proposal_rows, run_loop  # noqa: E402
from harness.core.record import RunFolder, call_row  # noqa: E402

# ONE starting setting, fixed before the long run and recorded in config.json.
# A deployment starts from a poor solution and improves it, and a single start
# gives the table one well-defined q_0, which a resting point needs since
# q* = inf{q > q_0 : D(q) <= 0}.
#
# Coverage of the quality range comes from the climb rather than from several
# starts. Pooling over starts was what confounded an earlier table, since the
# evaluator decides which qualities a loop visits and a quality-dependent curve
# then averages differently under each evaluator.
#
# This is also the lowest point of the quality probe's grid, so the probe measures
# the curves exactly at q_0, and it is the poorest controller on that grid.
START = (0.123, 0.052)     # q_0 = 0.0499

# The cart-pole start, a
# stabilizing gain at q_0 = 0.117, chosen before any loop ran.
CARTPOLE_START = (-1.25, -2.0, 18.6, 6.8)

BIN_EDGES = list(np.linspace(0.0, 1.0, 11))


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--issue", type=int, default=None, help="unused; the folder is named by --family")
    p.add_argument("--task", default="hill", choices=["hill", "cartpole"],
                   help="hill is the two-gain cruise controller, cartpole the "
                        "four-gain balancing controller")
    p.add_argument("--eval-server", default=None,
                   help="server for the evaluator or inspector when it differs "
                        "from --server, so two models can sit on two ports")
    p.add_argument("--family", dest="short", metavar="FAMILY", required=True,
                   help="the family the loops belong to; the rows go to results/loops/<family>/<condition>")
    p.add_argument("--condition", required=True)
    p.add_argument("--generator", required=True,
                   help="under --mechanism inspector this is the FIXER, which "
                        "receives the inspector's instruction")
    p.add_argument("--evaluator", default=None,
                   help="omit for the no-evaluator boundary arm")
    p.add_argument("--mechanism", default="gate",
                   choices=["gate", "inspector", "none", "simgate"])
    p.add_argument("--sim-criterion", default="comfort",
                   choices=["speed", "comfort", "full", "narrow"],
                   help="what the simulated gate scores a drive by. 'speed' is "
                        "settling time plus overshoot and ignores how hard the "
                        "car accelerated; 'comfort' also counts that, which the "
                        "scenario warns about and the held-out quality charges "
                        "for. Neither is the quality itself.")
    p.add_argument("--evidence", default="gains",
                   choices=["gains", "response", "response_only"])
    p.add_argument("--care", action="store_true",
                   help="added-care instruction, evidence held fixed")
    p.add_argument("--theory", action="store_true",
                   help="append general control knowledge to the evaluator "
                        "prompt, evidence held fixed")
    p.add_argument("--care-think", action="store_true",
                   help="added care by switching thinking on, evaluator only")
    p.add_argument("--think-both", action="store_true",
                   help="thinking on for BOTH roles. A different operating point, "
                        "not an added-care arm, so it is a separate flag.")
    p.add_argument("--perfect-inspector", action="store_true",
                   help="reference arm, consults the scoring script")
    p.add_argument("--bounded-inspector", action="store_true",
                   help="inspector names gain, direction AND one of "
                        "slightly/moderately/substantially, from a closed "
                        "vocabulary the harness renders into one sentence")
    p.add_argument("--max-factor", type=float, default=None,
                   help="step bound: no gain may be multiplied or divided by "
                        "more than this in one round. The fixer is told the "
                        "limit and the HARNESS clamps whatever comes back, so "
                        "the bound holds even when the model ignores it. It is "
                        "a property of the deployed system, not a leak.")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--rounds", type=int, default=150)
    p.add_argument("--start", default=None,
                   help='the one starting gain, e.g. "0.123,0.052"')
    p.add_argument("--c-e", type=float, default=1.0)
    p.add_argument("--c-g", type=float, default=1.0)
    # Default None sends no temperature, so each model's own Modelfile value
    # applies. A number here overrides a setting the model was tuned with, so
    # pass one only when the scenario is about sampling.
    p.add_argument("--gen-temp", type=float, default=None)
    p.add_argument("--eval-temp", type=float, default=None)
    p.add_argument("--server", default="local1",
                   help="gpu0, gpu1, local0, local1 or a full http:// URL")
    p.add_argument("--parallel", type=int, default=2,
                   help="whole seeds at once; never rounds within a seed")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="continue the rows already on disk")
    p.add_argument("--release", action="store_true",
                   help="unload this run's models at the end. Off by default: "
                        "the server is shared under a three-model cap, another "
                        "user may be on the same tag, and the next scenario "
                        "would pay a reload.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.overwrite and a.resume:
        print("--overwrite and --resume are mutually exclusive: one discards "
              "the rows already written and the other continues them.")
        return 2
    vector = a.task == "cartpole"
    plant = cartpole() if vector else hill_cruise()
    oracle = (vector_agents.CartOracle(plant) if vector else HillOracle(plant))
    oracle_lock = threading.Lock()
    start = (tuple(float(x) for x in a.start.split(","))
             if a.start else (CARTPOLE_START if vector else START))
    url = resolve_url(a.server)
    eval_url = resolve_url(a.eval_server) if a.eval_server else url

    rf = RunFolder(a.issue, a.short, condition=a.condition,
                   overwrite=a.overwrite, resume=a.resume)

    # Where each seed picks up. A seed with no rows starts fresh at `start`.
    last_by_seed, resume_notes = ({}, [])
    if a.resume:
        last_by_seed, resume_notes = rf.resume_state()
        for note in resume_notes:
            print(f"  resume: {note}", flush=True)

    rf.write_config(
        task=plant.name, optimal_gain=plant.optimal_gain().tolist(),
        generator=a.generator, evaluator=a.evaluator, mechanism=a.mechanism,
        evidence=a.evidence, care=a.care, theory=a.theory,
        theory_text=(THEORY if a.theory else None), care_think=a.care_think,
        perfect_inspector=a.perfect_inspector, seeds=a.seeds, rounds=a.rounds,
        start=list(start), q_0=oracle.score(start), bin_edges=BIN_EDGES,
        c_E=a.c_e, c_G=a.c_g, sim_criterion=a.sim_criterion,
        gen_temperature=(a.gen_temp if a.gen_temp is not None
                         else "model default (none sent)"),
        eval_temperature=(a.eval_temp if a.eval_temp is not None
                          else "model default (none sent)"),
        think=bool(a.care_think or a.think_both),
        think_generator=bool(a.think_both),
        think_evaluator=bool(a.care_think or a.think_both),
        server=a.server, eval_server=a.eval_server, gen_url=url, eval_url=eval_url,
        parallel=a.parallel, resumed=bool(a.resume),
        resume_from={str(k): v.get("round") for k, v in last_by_seed.items()},
        resume_notes=resume_notes,
        # Under the inspector mechanism the two roles are named differently:
        # the evaluator inspects and the generator is the fixer that carries the
        # repair out. Both are LLMs.
        inspector=(a.evaluator if a.mechanism == "inspector" else None),
        fixer=(a.generator if a.mechanism == "inspector" else None),
        bounded_inspector=a.bounded_inspector,
        magnitudes=(list(MAGNITUDES) if a.bounded_inspector else None),
        max_factor=a.max_factor,
        step_bound_note=(
            f"no gain may be multiplied or divided by more than {a.max_factor} "
            f"in one round. The fixer is told the limit in its prompt and the "
            f"harness clamps whatever comes back, so the bound holds even when "
            f"the model ignores it. It is part of the mechanism, not of the "
            f"model, and it is a property a deployed system would have."
            if a.max_factor else None),
        trigger_meaning=(
            "A=1 when a repair was applied, A=0 when the round produced no "
            "usable change (no usable inspector instruction, or a fixer answer "
            "that would not parse or was non-finite)"
            if a.mechanism == "inspector" else
            "A=1 when the evaluator accepted and the change was applied"),
        argv=" ".join(sys.argv[1:]))

    # Every inspector built, so the sentences it was asked to rewrite because
    # they carried a held-out word are reported and not silently dropped, and
    # every generator, so the number of steps the bound actually clamped is
    # reported rather than left invisible.
    inspectors: list = []
    generators: list = []

    def build_worker(seed: int):
        """One seed's own generator, evaluator, client and call log."""
        calls: list = []
        gen_client = control_client(a.generator, url, temperature=a.gen_temp,
                                    think=bool(a.think_both), retries=3)
        if vector:
            gen = vector_agents.CartGenerator(gen_client, start=tuple(start),
                                              log=calls, max_factor=a.max_factor)
        else:
            gen = HillGenerator(gen_client, start=tuple(start), log=calls,
                                max_factor=a.max_factor)
        generators.append(gen)

        evaluator = None
        if a.mechanism == "simgate":
            # No model. It simulates the drive and keeps the setting that scores
            # better on its own criterion, which is not the held-out quality.
            evaluator = ((vector_agents.CartSimGate if vector else SimGate)(
                plant, criterion=a.sim_criterion, log=calls))
        elif a.perfect_inspector:
            from harness.core.mechanisms import perfect_inspector
            evaluator = perfect_inspector(
                lambda k: _locked_score(oracle, oracle_lock, k))
        elif a.evaluator:
            ev_client = control_client(a.evaluator, eval_url,
                                       temperature=a.eval_temp,
                                       think=bool(a.care_think or a.think_both),
                                       retries=3)
            if a.mechanism == "inspector" and vector:
                evaluator = vector_agents.CartInspector(
                    ev_client, plant, evidence=a.evidence, log=calls)
                inspectors.append(evaluator)
            elif a.mechanism == "inspector":
                evaluator = HillInspector(ev_client, plant, log=calls,
                                          bounded=a.bounded_inspector)
                inspectors.append(evaluator)
            elif vector:
                evaluator = vector_agents.CartEvaluator(
                    ev_client, plant, evidence=a.evidence, care=a.care, log=calls)
            else:
                evaluator = HillEvaluator(ev_client, plant,
                                          evidence=a.evidence, care=a.care,
                                          theory=a.theory, log=calls)
        return gen, evaluator, calls

    class ThreadSafeOracle:
        """The held-out scorer, serialized. Called by the harness alone."""

        def score(self, payload):
            return _locked_score(oracle, oracle_lock, payload)

    safe_oracle = ThreadSafeOracle()
    t0 = time.time()
    failures: list = []
    done: dict = {}

    def run_seed(seed: int):
        gen, evaluator, calls = build_worker(seed)
        prev = last_by_seed.get(seed, last_by_seed.get(str(seed)))
        start_round = 0
        initial = None
        if prev is not None:
            start_round = int(prev["round"]) + 1
            k_after = prev.get("k_after")
            if k_after is None:
                print(f"  seed {seed}: last row has no k_after, so the setting "
                      f"it held is unknown; starting this seed fresh", flush=True)
                start_round = 0
            else:
                initial = tuple(float(x) for x in k_after)
                print(f"  seed {seed}: resuming at round {start_round} from "
                      f"k={initial}", flush=True)
        if start_round >= a.rounds:
            print(f"  seed {seed}: already complete ({start_round} rounds)",
                  flush=True)
            return None

        def on_round(r, gen=gen):
            # k_raw is the fixer's own answer before the step bound, and clamped
            # says whether the bound bit. Recording both is what makes every
            # clamp auditable offline without a re-run.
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
            # simgate is a gate whose evaluator happens to be a simulator
            # rather than a model, so the loop runs it under the gate mechanism
            # while the record keeps the name that says what it was.
            loop_mechanism = "gate" if a.mechanism == "simgate" else a.mechanism
            return run_loop(gen, evaluator, safe_oracle, mechanism=loop_mechanism,
                            n_rounds=a.rounds, seed=seed,
                            condition=a.condition, model=a.generator,
                            c_E=a.c_e, c_G=a.c_g,
                            rng=np.random.default_rng(1000 + seed),
                            on_round=on_round, start_round=start_round,
                            initial_payload=initial)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"seed {seed}: {type(exc).__name__}: {exc}")
            print(f"  seed {seed} failed: {type(exc).__name__}: {exc}",
                  flush=True)
            return None

    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as pool:
        for seed, run in zip(range(a.seeds),
                             pool.map(run_seed, range(a.seeds))):
            if run is not None:
                done[seed] = run
                print(f"  seed {seed} -> settled {run.settled_mean():.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    # Analysis is always over what is ON DISK, so a resumed run is summarized
    # from its whole trajectory and not only from the rounds this process ran.
    rows = [r for r in rf.read_proposals()]
    curves = estimate_curves(rows, BIN_EDGES)
    rf.write_curves(curves.as_dict())

    settled = _settled_by_seed(rf.read_rounds(), a.seeds)
    vals = [v for v in settled.values() if v is not None]
    pred = predict_qstar(curves, min_count=10)
    fit = fit_kappa_sigma(curves, qstar=float(np.mean(vals)) if vals else 0.5,
                          min_count=10)
    summary = {
        "condition": a.condition, "generator": a.generator,
        "evaluator": a.evaluator, "mechanism": a.mechanism,
        "start": list(start), "q_0": oracle.score(start),
        "n_seeds_on_disk": len(vals), "n_proposals": len(rows),
        "rounds_target": a.rounds,
        "rounds_per_seed": _rounds_per_seed(rf.read_rounds()),
        "failures": failures,
        # Delivered quality: the mean over the last fifth of each seed's
        # trajectory, then the mean and the seed-to-seed sd of that.
        "settled_mean": float(np.mean(vals)) if vals else None,
        "settled_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "settled_per_seed": settled,
        "qstar_prediction": pred, "kappa_sigma_fit": fit,
        "oracle_calls": oracle.calls,
        "inspector_leak_refusals": sum(i.leak_refusals for i in inspectors),
        "wall_s": round(time.time() - t0, 1),
        "resume_notes": resume_notes,
    }
    if a.release:
        release(a.generator, url)
        if a.evaluator and (a.evaluator != a.generator or eval_url != url):
            release(a.evaluator, eval_url)

    rf.write_summary(summary)
    rf.write_readme(f"# {a.short}, scenario `{a.condition}`\n\n"
                    f"```\n{json.dumps(summary, indent=1)[:2000]}\n```\n")
    m, s = summary["settled_mean"], summary["settled_sd"]
    print(f"\n{a.condition}: settled {m if m is None else round(m, 3)} "
          f"+-{round(s, 3)} over {len(vals)} seeds, {len(rows)} proposals, "
          f"{summary['wall_s']}s -> {rf.path}")
    return 0 if not failures else 1


def _locked_score(oracle, lock, payload) -> float:
    with lock:
        return oracle.score(payload)


def _rounds_per_seed(rounds) -> dict:
    out: dict = {}
    for r in rounds:
        out[str(r["seed"])] = out.get(str(r["seed"]), 0) + 1
    return out


def _settled_by_seed(rounds, n_seeds: int, tail_frac: float = 0.2) -> dict:
    """Delivered quality per seed, from the rows on disk.

    The last ``tail_frac`` of a seed's trajectory, which is the settled quality
    that the loop delivers. Computed from disk so a resumed seed is scored over
    its whole trajectory.
    """
    out: dict = {}
    for seed in range(n_seeds):
        traj = [float(r["q_after"]) for r in rounds if int(r["seed"]) == seed]
        if not traj:
            out[str(seed)] = None
            continue
        k = max(1, int(round(tail_frac * len(traj))))
        out[str(seed)] = float(np.mean(traj[-k:]))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
