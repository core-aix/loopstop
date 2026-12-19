"""The three loop mechanisms behind one interface.

``loop.py`` had ``run_gated_loop`` only. The gate loop, the inspector loop and the
two boundary arms must all produce the same record shape, so that every scenario
of a family is scored the same way.

Mechanisms
----------
``gate``
    The evaluator accepts or rejects. ``A=1`` applies the change. This is the
    mechanism ``run_gated_loop`` already ran.
``inspector``
    The evaluator names a location for a fixer and rejects nothing. **Two LLMs,
    in this order.** The inspector sees the current solution only, never a
    proposal, and says in words what should change and in which direction. The
    generator then sees the current solution AND that instruction and produces
    the revised solution: it is the fixer, and it alone chooses the numbers. The
    revised solution is applied unconditionally. ``A=1`` records that the repair
    actually happened, and ``A=0`` a round that produced no usable change, for
    instance when the inspector gives no usable instruction or the fixer returns
    an unparseable or non-finite answer. ``Delta`` is the true change of what was
    applied, its collateral damage included. This is the common deployed pattern,
    since a deployed agent applies each change and almost never rolls one back.

    The inspector must expose ``inspect(current) -> Optional[str]`` and the
    generator ``propose(current, instruction=...)``. An earlier version instead
    let the evaluator both decide and apply a fixed multiplicative step, which
    discarded the generator's proposal and left only one LLM in the loop. That
    path is gone, and with it the ``fixer`` argument.
``none``
    No evaluator, every proposal applied, so ``A == 1`` always. The boundary arm
    with ``rho_e_bar == 1``, which rests at the first level where the offered gain
    stops exceeding the offered harm.

The ``perfect_inspector`` evaluator in this module is the other boundary arm,
with ``beta == 0``, resting at the frontier ``q_G``. It is the **only** place in
the harness where a decision may consult the scoring script, and it is a
reference arm that no deployment can have. Both boundary arms are labelled as
reference arms, and the paper reports neither.

The ``c``-scaled loop
---------------------
For ``c`` in ``(0,1]`` an ordinary round happens with probability ``c`` and
otherwise the quality is unchanged. It is realized as ``c = c_E * c_G``, with a
share ``1-c_E`` of the evaluator's accepts overridden to rejects and the
generator proposing only with probability ``c_G``. That multiplies ``alpha`` and
``beta`` by ``c_E`` and both offered magnitudes by ``c_G``, so the common factors
cancel in both ratios, both curves are unchanged, and the drift becomes
``c*D(q)``. The LLM evaluator still decides normally, and the override is a
harness operation on its verdict.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

GATE = "gate"
INSPECTOR = "inspector"
NONE = "none"
MECHANISMS = (GATE, INSPECTOR, NONE)


@dataclass
class Round:
    """One round, in the shape every mechanism writes."""

    seed: int
    round: int
    q_before: float
    delta: float          # true change the applied proposal made, 0 if nothing applied
    q_after: float
    trigger: int          # A in {0,1}
    proposed: bool        # False when a c_G draw skipped the round
    mechanism: str
    condition: str
    model: str = ""
    meta: dict = field(default_factory=dict)

    def proposal_row(self) -> dict:
        from .record import proposal_row
        return proposal_row(
            seed=self.seed, round=self.round, q_before=self.q_before,
            delta=self.delta, q_after=self.q_after, trigger=self.trigger,
            condition=self.condition, mechanism=self.mechanism, model=self.model,
            proposed=self.proposed, **self.meta)


@dataclass
class LoopRun:
    seed: int
    mechanism: str
    condition: str
    rounds: List[Round] = field(default_factory=list)

    @property
    def trajectory(self) -> np.ndarray:
        return np.array([r.q_after for r in self.rounds], dtype=float)

    def settled_mean(self, tail_frac: float = 0.2) -> float:
        traj = self.trajectory
        if traj.size == 0:
            return float("nan")
        k = max(1, int(round(tail_frac * traj.size)))
        return float(np.mean(traj[-k:]))

    def best_attempt(self, q0: Optional[float] = None) -> float:
        """``max_{t<=N} q_t``, with the starting checkpoint counted."""
        traj = self.trajectory
        vals = traj if q0 is None else np.concatenate([[q0], traj])
        return float(np.max(vals)) if vals.size else float("nan")


def perfect_inspector(score: Callable[[Any], float]):
    """The ``beta == 0`` reference arm, triggering exactly when ``Delta > 0``.

    REFERENCE ARM. This consults the scoring script inside a decision, which no
    deployment can do. Never present it as a condition of the framework.

    It is an accept-or-reject rule, so it runs under the ``gate`` mechanism. The
    ``inspector`` mechanism rejects nothing and cannot express it.
    """

    def decide(current: Any, proposal: Any, q_before: float) -> bool:
        return score(proposal) > q_before

    decide.is_reference_arm = True  # type: ignore[attr-defined]
    decide.name = "perfect-inspector"  # type: ignore[attr-defined]
    return decide


def payload_json(payload: Any) -> Any:
    """A JSON-able view of whatever the loop is carrying.

    The control task's payload is a ``(k1, k2)`` gain. Recording it on every
    round is what lets a killed run resume: without the setting the loop held
    when it stopped, round ``t+1`` has nothing to propose from.
    """
    if isinstance(payload, (tuple, list)):
        try:
            return [float(v) for v in payload]
        except (TypeError, ValueError):
            return [str(v) for v in payload]
    if isinstance(payload, (int, float, str)) or payload is None:
        return payload
    return str(payload)


def run_loop(generator, evaluator, oracle, *, mechanism: str, n_rounds: int,
             seed: int, condition: str = "default", model: str = "",
             c_E: float = 1.0, c_G: float = 1.0,
             rng: Optional[np.random.Generator] = None,
             stop_after_no_change: Optional[int] = None,
             on_round: Optional[Callable[["Round"], None]] = None,
             start_round: int = 0,
             initial_payload: Any = None) -> LoopRun:
    """Run one loop under one mechanism.

    Parameters
    ----------
    generator:
        ``initial()`` and ``propose(current)``. Never sees the true quality.
    on_round:
        Called with each ``Round`` the moment it completes, before the next
        round starts. This is the checkpoint hook: the runner writes the row to
        disk there, so a run killed at any point has every finished round.
    start_round, initial_payload:
        Resume. ``start_round`` is the first round index to run and
        ``initial_payload`` is the setting the loop was holding, read from the
        last recorded round's ``k_after``. Resume reproduces the sequence
        exactly only when ``c_E == c_G == 1``, since the coin draws that the
        scaled loop makes are not replayed; both are 1 in every run of the paper.
    evaluator:
        For ``gate``, a callable ``(current, proposal, q_before) -> bool``, or an
        object with ``.accept(current, proposal)``. For ``inspector``, an object
        with ``.inspect(current) -> Optional[str]``, which sees no proposal and
        rejects nothing. Ignored for ``none``.
    oracle:
        ``score(payload) -> q``. The harness alone calls it, after a proposal is
        fixed.
    mechanism:
        One of ``gate``, ``inspector``, ``none``.
    c_E, c_G:
        The two factors of the ``c``-scaled loop, both in ``(0,1]``. ``c_E``
        overrides that share of accepts to rejects, ``c_G`` is the probability the
        generator proposes at all. ``c_E`` has no meaning under ``inspector``,
        which rejects nothing, so it must be left at 1 there.
    """
    if mechanism not in MECHANISMS:
        raise ValueError(f"mechanism must be one of {MECHANISMS}, got {mechanism!r}")
    if not (0.0 < c_E <= 1.0 and 0.0 < c_G <= 1.0):
        raise ValueError("c_E and c_G must lie in (0, 1]")
    if mechanism == INSPECTOR:
        if c_E != 1.0:
            raise ValueError(
                "c_E overrides accepts to rejects, and the inspector rejects "
                "nothing, so c_E has no meaning under it")
        if not hasattr(evaluator, "inspect"):
            raise ValueError(
                "the inspector mechanism needs an evaluator with "
                "inspect(current) -> Optional[str]. It sees no proposal and "
                "rejects nothing; the generator is the fixer.")
    rng = rng or np.random.default_rng(seed)

    current = generator.initial() if initial_payload is None else initial_payload
    q_cur = oracle.score(current)
    run = LoopRun(seed=seed, mechanism=mechanism, condition=condition)

    def emit(r: Round) -> None:
        run.rounds.append(r)
        if on_round is not None:
            on_round(r)

    stale = 0
    for t in range(start_round, n_rounds):
        q_before = q_cur

        # c_G: the generator proposes only with probability c_G.
        if rng.random() >= c_G:
            emit(Round(
                seed=seed, round=t, q_before=q_before, delta=0.0, q_after=q_cur,
                trigger=0, proposed=False, mechanism=mechanism,
                condition=condition, model=model,
                meta={"k_after": payload_json(current), "k_proposed": None}))
            stale += 1
            if stop_after_no_change is not None and stale >= stop_after_no_change:
                break
            continue

        if mechanism == INSPECTOR:
            # Inspector first: it sees the current setting only and says what to
            # change. Then the generator, as the fixer, sees the setting AND that
            # instruction and produces the revised setting, which is applied
            # unconditionally. A = 1 records that a repair actually happened.
            instruction, why = None, None
            try:
                instruction = evaluator.inspect(current)
                if instruction is None:
                    why = "inspector gave no usable instruction"
            except Exception as exc:  # noqa: BLE001
                why = f"inspector call failed: {type(exc).__name__}: {exc}"

            applied = None
            if instruction is not None:
                try:
                    applied = generator.propose(current, instruction=instruction)
                except Exception as exc:  # noqa: BLE001
                    why = f"fixer gave no usable setting: {type(exc).__name__}: {exc}"

            if applied is None:
                # No repair happened, so A = 0 and the quality is unchanged.
                # The round is still a proposal row, since dropping it would
                # leave the trigger identically 1 and alpha and beta unmeasurable.
                emit(Round(
                    seed=seed, round=t, q_before=q_before, delta=0.0,
                    q_after=q_cur, trigger=0, proposed=True,
                    mechanism=mechanism, condition=condition, model=model,
                    meta={"k_after": payload_json(current), "k_proposed": None,
                          "k_applied": None, "instruction": instruction,
                          "no_change": why}))
                stale += 1
                if stop_after_no_change is not None and stale >= stop_after_no_change:
                    break
                continue

            q_new = oracle.score(applied)
            delta = q_new - q_before
            current, q_cur = applied, q_new
            stale = 0
            emit(Round(
                seed=seed, round=t, q_before=q_before, delta=float(delta),
                q_after=float(q_cur), trigger=1, proposed=True,
                mechanism=mechanism, condition=condition, model=model,
                meta={"k_after": payload_json(current),
                      "k_proposed": payload_json(applied),
                      "k_applied": payload_json(applied),
                      "instruction": instruction, "no_change": None}))
            continue

        try:
            proposal = generator.propose(current)
        except Exception as exc:  # noqa: BLE001
            # The generator produced nothing usable, so no proposal exists and
            # there is no true change to classify. The round is recorded with
            # proposed=False and the setting is kept. Dropping the round would
            # hide how often the generator returns nothing, which is a property
            # of the generator worth reading off the run; marking it proposed
            # would enter it as a declining proposal of harm zero, which it is
            # not. A small model reasoning at length fails this way often enough
            # that letting the exception escape ends the seed within a few
            # rounds, which is what it used to do.
            emit(Round(
                seed=seed, round=t, q_before=q_before, delta=0.0, q_after=q_cur,
                trigger=0, proposed=False, mechanism=mechanism,
                condition=condition, model=model,
                meta={"k_after": payload_json(current), "k_proposed": None,
                      "no_proposal": f"{type(exc).__name__}: {exc}"[:300]}))
            stale += 1
            if stop_after_no_change is not None and stale >= stop_after_no_change:
                break
            continue

        if mechanism == NONE:
            verdict = True
        else:
            try:
                verdict = _decide(evaluator, current, proposal, q_before)
            except Exception as exc:  # noqa: BLE001
                # A proposal exists but carries no verdict, so it cannot be
                # counted as admitted or declined and must not enter alpha or
                # beta. Record it with proposed=False, keeping the proposed
                # setting in the row so the round stays auditable.
                emit(Round(
                    seed=seed, round=t, q_before=q_before, delta=0.0,
                    q_after=q_cur, trigger=0, proposed=False,
                    mechanism=mechanism, condition=condition, model=model,
                    meta={"k_after": payload_json(current),
                          "k_proposed": payload_json(proposal),
                          "no_verdict": f"{type(exc).__name__}: {exc}"[:300]}))
                stale += 1
                if stop_after_no_change is not None and stale >= stop_after_no_change:
                    break
                continue
            # c_E: override a share 1-c_E of the accepts to rejects.
            if verdict and c_E < 1.0 and rng.random() >= c_E:
                verdict = False

        applied = proposal
        if verdict:
            q_new = oracle.score(applied)
            delta = q_new - q_before
            current, q_cur = applied, q_new
            stale = 0
        else:
            # A rejected proposal leaves the quality where it was. Its true change
            # is still recorded, since alpha and beta are measured over every
            # proposal the generator made, admitted or not.
            delta = oracle.score(proposal) - q_before
            stale += 1

        # k_after is the setting the loop HOLDS once this round is applied, and
        # k_proposed is what the generator offered. A resumed loop restarts from
        # k_after, and the pair is what makes a trajectory auditable offline.
        emit(Round(
            seed=seed, round=t, q_before=q_before, delta=float(delta),
            q_after=float(q_cur), trigger=int(bool(verdict)), proposed=True,
            mechanism=mechanism, condition=condition, model=model,
            meta={"k_after": payload_json(current),
                  "k_proposed": payload_json(proposal),
                  "k_applied": payload_json(applied) if verdict else None}))

        if stop_after_no_change is not None and stale >= stop_after_no_change:
            break
    return run


def _decide(evaluator, current, proposal, q_before) -> bool:
    if evaluator is None:
        raise ValueError("this mechanism needs an evaluator")
    if hasattr(evaluator, "accept"):
        return bool(evaluator.accept(current, proposal))
    try:
        return bool(evaluator(current, proposal, q_before))
    except TypeError:
        return bool(evaluator(current, proposal))


def proposal_rows(runs: Sequence[LoopRun]) -> List[dict]:
    """Every proposal from every run, in the schema of ``record.proposal_row``.

    Rounds in which the generator did not propose are dropped, since they are not
    proposals and would otherwise enter ``p`` as declining proposals of harm zero.
    """
    return [r.proposal_row() for run in runs for r in run.rounds if r.proposed]
