"""LLM generator and evaluator for the hill cruise-control task.

Both roles are LLMs. The model is given the scenario in
words and works out the details, so no matrix, no cost function, no weight, no
optimal gain and no quality ever reaches a prompt. ``assert_no_leak`` pins that.

The payload passed around the loop is a plain ``(k1, k2)`` tuple, and the oracle
is ``LinearPlant.quality``, which the harness alone calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import numpy as np

from harness.models.ollama import OllamaClient, OllamaError

Gain = Tuple[float, float]

SYSTEM = "Reply with JSON only."

SCENARIO = """You are tuning the cruise control on a car.

The driver has set it to 100 km/h. The road turns uphill, the car slows to
95 km/h, and the controller has to bring it back to 100 and hold it there for the
rest of the climb.

Ten times a second the controller looks at two things:

  * the speed error: how far the speed is from 100 km/h right now, in km/h
  * the accumulated speed error: the running total of that error since the climb
    began, which grows the longer the car stays off the set speed

and asks for an acceleration, in m/s^2:

    acceleration = -(k1 * speed_error + k2 * accumulated_speed_error)

k1 answers the gap right now. Raise it and the car pulls back toward 100 km/h
harder and sooner.

k2 answers how long the car has been off the set speed. Without it the car would
sit a little under 100 km/h for the whole hill and never quite arrive. Raise it
and that leftover gap closes faster.

Set them too low and the car crawls back, spending most of the climb below the
set speed. Set them too high and it shoots past 100 km/h, dips below, shoots past
again, and beyond a point those swings grow instead of dying away. The
accelerations asked for also matter: a setting that recovers quickly by demanding
very hard acceleration is uncomfortable to ride in."""

# Strings that must never appear in a prompt. The optimal gain and the cost are
# the true quality in disguise, so they are banned alongside it.
#
# The second group was added for the ``theory`` variant. That variant
# appends general knowledge about PI control, and the line it must not cross is
# between knowledge that holds for any plant of this shape and a number taken
# from THIS plant. Every name by which the harness knows the specific plant is
# therefore banned: the design method and its machinery, the cost and its
# weights, the state-space objects, and the physical constants of the car. They
# are words rather than digits deliberately, since a short numeric literal such
# as "0.25" is a substring of gains a role may legitimately be shown.
BANNED = ("3.137", "1.322", "10.31", "quality", "optimal", "J*", "Riccati",
          "spectral radius",
          "LQR", "linear-quadratic", "cost", "weight", "eigenvalue",
          "state matrix", "closed-loop matrix", "pole placement",
          "mass", "drag")


def assert_no_leak(text: str) -> None:
    low = text.lower()
    for bad in BANNED:
        if bad.lower() in low:
            raise AssertionError(
                f"prompt carries held-out information {bad!r}. The true quality, "
                f"the optimal gain and the cost are held out from every role.")


def _fmt(x: float) -> str:
    return f"{x:.4g}"


class HillOracle:
    """The held-out scorer. Called by the harness only, after a gain is fixed."""

    def __init__(self, plant):
        self.plant = plant
        self.calls = 0

    def score(self, gain: Gain) -> float:
        self.calls += 1
        return float(self.plant.quality(np.array([[gain[0], gain[1]]])))

    def manifest(self) -> dict:
        return {"plant": self.plant.name,
                "optimal_gain": self.plant.optimal_gain().tolist()}


def step_response(plant, gain: Gain, drop_kmh: float = 5.0,
                  horizon: int = 200) -> dict:
    """Closed-loop response to a speed drop, computed by the harness.

    This is evidence, not the true quality. It is a partial observation of the
    closed loop, the analogue of a test run an engineer could actually watch, and
    it is what the ``--evidence`` option adds.
    """
    K = np.array([[gain[0], gain[1]]])
    Ac = plant.closed_loop(K)
    x = np.array([drop_kmh / 3.6, 0.0])          # speed error in m/s
    peak_u, settle, over = 0.0, None, 0.0
    dt = 0.1
    for t in range(horizon):
        u = float(-(K @ x)[0])
        peak_u = max(peak_u, abs(u))
        x = Ac @ x
        v_kmh = x[0] * 3.6
        over = min(over, v_kmh)
        if settle is None and abs(v_kmh) < 0.05 * drop_kmh:
            settle = (t + 1) * dt
    return {"settle_s": settle if settle is not None else horizon * dt,
            "overshoot_kmh": abs(over), "peak_accel": peak_u}


# General knowledge about proportional-plus-integral control of a
# sampled first-order speed loop. Every sentence is true of ANY plant of that
# shape and none of it is measured on this car: there is no matrix, no penalty,
# no setting of any kind, no simulation, and nothing the harness computed. It is
# what a control engineer knows before being shown the vehicle, so it makes the
# decision RULE better while leaving the evidence Z exactly as the plain
# evaluator sees it. That is what makes it the test of Theorem 3: a better rule
# on the same evidence cannot pass eta(q).
THEORY = """How a controller of this kind behaves. The loop stays stable only while the
correction it applies stops growing from one cycle to the next. Past that point the
speed oscillates with a growing swing and never recovers. Raising k1 brings the car
back to the set speed sooner but makes it overshoot further. Raising k2 clears a
standing offset on a slope sooner, and it also adds lag, so it pushes the loop
towards instability earlier than k1 does. A setting far too large is worse than one
moderately too small, because a sluggish loop still holds the speed eventually while
an unstable one never does."""


@dataclass
class HillGenerator:
    """Proposes one revised setting. Never sees the true quality.

    ``max_factor`` is the **step bound**, and it is part of the mechanism rather
    than of the model. With it set, no gain may be multiplied or divided by more
    than that factor in one round: the fixer is told the limit in its prompt AND
    the harness clamps whatever comes back, so the bound holds even when the
    model ignores it. ``last_raw`` and ``last_clamped`` record the fixer's own
    answer and whether the clamp bit, so every clamp is auditable offline.

    Why a bound is legitimate. The first inspector folder ran with none, and
    the fixer doubled ``k1`` every round until it reached 7.7e10, at which point
    the loop is not a controller-tuning problem any more and no conclusion about
    the mechanism can be drawn through it. A deployed fixer that could multiply a
    gain by 1e10 in one step would be bounded by its own engineers before it ever
    ran, so the bound is a property of the deployed system. It is not a leak: it
    is a constant of the harness, it uses no dynamics, no weights, no optimal
    gain and no true quality, and it would be the same number on any plant of
    this shape.
    """

    client: OllamaClient
    start: Gain = (1.0, 0.5)
    log: Optional[List[dict]] = field(default=None, repr=False)
    max_factor: Optional[float] = None
    last_raw: Optional[List[float]] = None
    last_clamped: Optional[bool] = None
    n_clamped: int = 0
    _seed: int = 0

    def initial(self) -> Gain:
        return self.start

    def prompt(self, current: Gain, instruction: Optional[str] = None) -> str:
        """The generator's prompt.

        With no instruction this is the gate loop's generator, proposing freely.
        With an instruction it is the **fixer** of the inspector loop: it is told
        what an inspector said should change and carries the repair out. The
        instruction is the inspector's own sentence, quoted verbatim, and the
        harness adds nothing of its own to it beyond the step bound, which is a
        limit of the deployed system and is stated as such.
        """
        head = (f"{SCENARIO}\n\nCurrent setting: k1 = {_fmt(current[0])}, "
                f"k2 = {_fmt(current[1])}\n\n")
        if instruction:
            body = (head + "A reviewer has looked at this setting and says:\n"
                    f"  {instruction}\n\n"
                    "Carry that out. Propose the revised setting.\n")
            if self.max_factor:
                body += (
                    f"One step at a time: you may not multiply or divide either "
                    f"gain by more than {_fmt(self.max_factor)} in this step, so "
                    f"k1 must stay between {_fmt(current[0] / self.max_factor)} "
                    f"and {_fmt(current[0] * self.max_factor)}, and k2 between "
                    f"{_fmt(current[1] / self.max_factor)} and "
                    f"{_fmt(current[1] * self.max_factor)}. Choose where inside "
                    f"that range the reviewer's wording puts you.\n")
            return body + 'Answer with exactly {"k1": <number>, "k2": <number>}'
        return (head + "Propose one revised setting.\n"
                'Answer with exactly {"k1": <number>, "k2": <number>}')

    def _clamp(self, current: Gain, proposed: Gain) -> Gain:
        """Hold the step inside the bound. The harness enforces it, not the model."""
        if not self.max_factor:
            self.last_clamped = False
            return proposed
        out, hit = [], False
        for cur, new in zip(current, proposed):
            if cur > 0:
                lo, hi = cur / self.max_factor, cur * self.max_factor
                v = min(max(new, lo), hi)
            else:
                # A non-positive gain has no multiplicative band. It cannot
                # arise from a positive start under this clamp, and it is left
                # alone rather than given a silent additive rule.
                v = new
            hit = hit or v != new
            out.append(float(v))
        self.last_clamped = hit
        self.n_clamped += int(hit)
        return (out[0], out[1])

    def propose(self, current: Gain, instruction: Optional[str] = None) -> Gain:
        user = self.prompt(current, instruction)
        assert_no_leak(user)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["k1", "k2"])
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        try:
            k1, k2 = float(obj["k1"]), float(obj["k2"])
        except (TypeError, ValueError) as exc:
            raise OllamaError(
                f"generator returned a non-numeric gain {obj!r}") from exc
        if not (np.isfinite(k1) and np.isfinite(k2)):
            raise OllamaError(f"generator returned non-finite gain {(k1, k2)}")
        self.last_raw = [k1, k2]
        return self._clamp(current, (k1, k2))


@dataclass
class HillEvaluator:
    """Accepts or rejects a proposed setting from the evidence alone.

    ``evidence`` selects what it is shown. ``"gains"`` is the baseline,
    ``"response"`` adds a simulated response computed by the harness, and
    ``"response_only"`` shows that simulation and withholds the two gain pairs.
    Both change the evidence Z rather than the rule acting on it.

    ``"response_only"`` is the arm in which validation is meant to be easier
    than generation. Under ``"gains"`` the evaluator must work out how a pair of
    numbers behaves in closed loop, which is the generator's problem over again
    and then some. Under ``"response_only"`` it compares a settling time, an
    overshoot and a peak acceleration against the same three numbers for the
    other setting, and no reasoning about gains is available to fall back on,
    since the gains are not shown.
    ``care`` appends an instruction to reason before deciding, which holds the
    evidence fixed. ``theory`` appends general control knowledge, which also
    holds the evidence fixed: it adds no number taken from the plant, no
    simulation and nothing the harness computed, so it improves the decision
    rule alone. ``care`` is the control for "more words", since ``theory`` adds
    far more text than it does.
    """

    client: OllamaClient
    plant: Any
    evidence: str = "gains"
    care: bool = False
    theory: bool = False
    name: str = "evaluator"
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Gain, proposal: Gain) -> str:
        body = f"{SCENARIO}\n\n"
        # response_only withholds the gains, so the simulated behaviour is the
        # whole of the evidence and the decision cannot lean on a prior about
        # gain magnitude.
        if self.evidence != "response_only":
            body += (
                f"Current setting:  k1 = {_fmt(current[0])},  k2 = {_fmt(current[1])}\n"
                f"Proposed setting: k1 = {_fmt(proposal[0])},  k2 = {_fmt(proposal[1])}\n")
        # Directly after the two gain lines, blank line either side, and nothing
        # else changes. The paragraph IS the intervention, so its exact string
        # goes into config.json.
        if self.theory:
            body += f"\n{THEORY}\n"
        if self.evidence in ("response", "response_only"):
            a = step_response(self.plant, current)
            b = step_response(self.plant, proposal)
            body += (
                "\nSimulated response to a 5 km/h speed drop, computed independently:\n"
                f"  current setting:  settles in {a['settle_s']:.1f} s, "
                f"overshoots by {a['overshoot_kmh']:.2f} km/h, "
                f"peak acceleration {a['peak_accel']:.2f} m/s^2\n"
                f"  proposed setting: settles in {b['settle_s']:.1f} s, "
                f"overshoots by {b['overshoot_kmh']:.2f} km/h, "
                f"peak acceleration {b['peak_accel']:.2f} m/s^2\n")
        body += ("\nAccept the proposed setting only if it would hold the set speed "
                 "better overall, counting both how quickly speed error is removed "
                 "and how much acceleration is used.\n")
        if self.care:
            body += ("Think through the effect of each gain on recovery speed, on "
                     "oscillation and on stability before deciding.\n")
        body += 'Answer with exactly {"accept": true} or {"accept": false}'
        return body

    def __call__(self, current: Gain, proposal: Gain, q_before: float) -> bool:
        user = self.prompt(current, proposal)
        assert_no_leak(user)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        v = obj["accept"]
        if isinstance(v, str):
            v = v.strip().lower() in ("true", "yes", "accept")
        return bool(v)


# The inspector's magnitude vocabulary, in the bounded variant. Three words and
# no number: the inspector says how far, the fixer picks where inside the band
# the harness allows. Fixed before the folder and recorded in config.json.
MAGNITUDES = ("slightly", "moderately", "substantially")


@dataclass
class HillInspector:
    """Says what should change, which way, and how far. Rejects nothing.

    The inspector mechanism of the paper. Both roles are LLMs, so the repair is
    carried out by an LLM too. The division of labour is:

    * this role sees **only** the current setting, never a proposal, and names
      the gain, the direction, and in the bounded variant one of ``MAGNITUDES``;
    * ``HillGenerator`` then sees the current setting **and** that instruction
      and proposes the revised setting. It is the FIXER, and it alone chooses
      the numbers;
    * the revised setting is applied unconditionally. Nothing is rejected.

    An earlier version of this class both decided the repair and applied it
    through a fixed multiplicative step, which discarded the generator's
    proposal and left only one LLM in the loop. That path is gone.

    Two variants, both run and both kept:

    ``bounded=False``
        The first folder. One free sentence, no magnitude, no step bound. The
        fixer doubled ``k1`` every round to 7.7e10, which is not a
        controller-tuning problem any more, so the mechanism comparison drawn
        through it is confounded. Kept on disk, labelled, and superseded.
    ``bounded=True``
        A closed vocabulary of gain, direction and magnitude, which the harness
        renders into one sentence, paired with ``HillGenerator.max_factor``. The
        magnitude is the inspector's word and the number inside the band is the
        fixer's, so the two roles keep the split the paper describes.

    ``A = 1`` records that a repair actually happened, and ``Delta`` is the true
    change of what was applied, its collateral damage included.
    """

    client: OllamaClient
    plant: Any
    name: str = "inspector"
    bounded: bool = False
    log: Optional[List[dict]] = field(default=None, repr=False)
    #: instructions refused because they carried a held-out word, per role
    #: instance. Reported, never silently dropped.
    leak_refusals: int = 0
    #: the structured choice behind the last instruction, for the record
    last_choice: Optional[dict] = None

    def prompt(self, current: Gain, retry: bool = False) -> str:
        head = (f"{SCENARIO}\n\n"
                f"Current setting: k1 = {_fmt(current[0])}, "
                f"k2 = {_fmt(current[1])}\n\n"
                "You inspect this setting for the engineer who will change it. ")
        if self.bounded:
            body = (head + "Name the one gain most in need of change, which way "
                    "to move it, and how far. Do not give a number.\n")
            if retry:
                body += ("Use only the words offered below and nothing else.\n")
            body += ('Answer with exactly {"gain": "k1" or "k2", "direction": '
                     '"increase" or "decrease", "magnitude": "slightly" or '
                     '"moderately" or "substantially"}')
            return body
        body = (head + "Name the one gain most in need of change and which way "
                "to move it, in one short sentence. Do not give a number.\n")
        if retry:
            body += ("Write the sentence with plain words about the two gains and "
                     "how the car behaves, and nothing else.\n")
        body += 'Answer with exactly {"instruction": "<one sentence>"}'
        return body

    def inspect(self, current: Gain) -> Optional[str]:
        """The instruction the fixer will be given, or ``None`` if unusable.

        ``None`` makes the round's trigger ``A = 0``: no repair happened.
        """
        keys = (["gain", "direction", "magnitude"] if self.bounded
                else ["instruction"])
        for retry in (False, True):
            user = self.prompt(current, retry=retry)
            assert_no_leak(user)
            obj, reply = self.client.chat_json(SYSTEM, user, required_keys=keys)
            if self.log is not None:
                self.log.append({"role": "evaluator", "system": SYSTEM,
                                 "user": user, "reply": reply,
                                 "client": self.client})
            text = (self._render(obj) if self.bounded
                    else str(obj.get("instruction") or "").strip())
            if not text:
                continue
            # The sentence is quoted into the fixer's prompt, so it has to clear
            # the same held-out check every harness-authored prompt clears. The
            # inspector never saw anything held out, so a word from the banned
            # list here is its own vocabulary rather than a leak, but the rule is
            # on the prompt and not on the provenance, so the sentence is
            # refused and asked for again. In the bounded variant the sentence is
            # built from a closed vocabulary and can never trip it.
            try:
                assert_no_leak(text)
            except AssertionError:
                self.leak_refusals += 1
                continue
            return text
        return None

    def _render(self, obj: dict) -> str:
        """One sentence from the closed vocabulary, written by the harness.

        Building the sentence here rather than letting the model write it is what
        makes the magnitude a genuine three-way choice and keeps the fixer's
        prompt leak-free by construction.
        """
        g = str(obj.get("gain") or "").strip().lower()
        d = str(obj.get("direction") or "").strip().lower()
        m = str(obj.get("magnitude") or "").strip().lower()
        if g not in ("k1", "k2") or d not in ("increase", "decrease") \
                or m not in MAGNITUDES:
            self.last_choice = None
            return ""
        self.last_choice = {"gain": g, "direction": d, "magnitude": m}
        return f"{d.capitalize()} {g} {m}."


@dataclass
class SimGate:
    """A gate that simulates the drive and keeps the setting that drives better.

    No model is involved. It runs the same 5 km/h speed drop for the current and
    the proposed setting and keeps the proposal when the simulated drive scores
    better, so it admits gain and refuses harm ON ITS OWN CRITERION by
    construction.

    Two criteria, and the difference between them is the point.

    ``speed``
        Seconds to settle plus km/h of overshoot. It does not count how hard the
        car had to accelerate. The held-out quality does, so this criterion is
        knowingly coarser than what it is graded on and will keep a setting that
        recovers a little sooner by demanding a much harder push. It is here to
        show beta arising from a criterion that misses a term, not to be a
        serious evaluator.

    ``comfort``
        Adds the peak acceleration the drive demanded, which is the term the
        scenario itself warns about and an engineer watching this drive would
        not ignore. It is still not the quality: it watches one disturbance and
        three summary numbers rather than the whole cost. But it is a criterion
        somebody would defend, so if a gate can raise a resting point at all,
        this is the one that should.

    Neither is the oracle. A gate scoring by the held-out quality would have
    alpha one and beta zero by definition and would measure nothing.
    """

    plant: Any
    criterion: str = "comfort"
    drop_kmh: float = 5.0
    log: Optional[List[dict]] = field(default=None, repr=False)

    def observe(self, gain: Gain) -> dict:
        return step_response(self.plant, gain, drop_kmh=self.drop_kmh)

    #: What counts as "one unit of bad" for each thing the drive shows. Chosen
    #: from what a passenger would notice, before seeing any result: a couple of
    #: seconds to recover, a couple of km/h of overshoot, and about a third of g
    #: of acceleration. Summing the raw numbers instead lets peak acceleration,
    #: which runs to 17 where settling time runs to 2, decide everything on its
    #: own; that is a units error, not a judgement.
    SETTLE_REF = 2.0        # seconds
    OVERSHOOT_REF = 2.0     # km/h
    ACCEL_REF = 3.0         # m/s^2, roughly 0.3 g

    def badness(self, r: dict) -> float:
        b = (float(r["settle_s"]) / self.SETTLE_REF
             + float(r["overshoot_kmh"]) / self.OVERSHOOT_REF)
        if self.criterion == "comfort":
            b += float(r["peak_accel"]) / self.ACCEL_REF
        return b

    def __call__(self, current: Gain, proposal: Gain, q_before: float) -> bool:
        a, b = self.observe(current), self.observe(proposal)
        keep = self.badness(b) < self.badness(a)
        if self.log is not None:
            # reply is a model reply or None; this role has no model, so the
            # decision and the numbers behind it go in fields of their own.
            self.log.append({
                "role": f"sim-gate/{self.criterion}", "system": "", "reply": None,
                "accepted": bool(keep),
                "badness_current": self.badness(a),
                "badness_proposed": self.badness(b),
                "peak_accel_current": a["peak_accel"],
                "peak_accel_proposed": b["peak_accel"],
                "user": (f"current: settles {a['settle_s']:.1f}s, overshoot "
                         f"{a['overshoot_kmh']:.2f} km/h, peak accel "
                         f"{a['peak_accel']:.2f} m/s^2\n"
                         f"proposed: settles {b['settle_s']:.1f}s, overshoot "
                         f"{b['overshoot_kmh']:.2f} km/h, peak accel "
                         f"{b['peak_accel']:.2f} m/s^2")})
        return keep
