"""The ship-heading autopilot: the third controller family.

A ship's yaw follows Nomoto's first-order model, the textbook model of
ship steering (Nomoto et al. 1957; Fossen, Handbook of Marine Craft Hydrodynamics
and Motion Control, 2011, Section 7.2):

    d(psi)/dt = r,        T dr/dt = -r + K delta,

with ``psi`` the heading, ``r`` the turn rate, ``delta`` the rudder angle,
``K`` the rudder gain (1/s) and ``T`` the time constant (s). The autopilot is the
usual proportional, derivative and integral law on the heading error,

    delta = -(k1 * psi_e + k2 * r + k3 * z),        dz/dt = psi_e,

so the state is ``[heading error in degrees, turn rate in degrees per second,
accumulated heading error in degree-seconds]``, the input is the rudder in
degrees, and the gain vector has three entries, all positive at a sensible
setting. A steady wind on the beam is a constant yaw moment, which shifts the
equilibrium and is rejected by the integral, so, as with the grade of the hill in
cruise control, it enters neither ``A`` nor ``B``.

The loop samples twice a second (``dt = 0.5`` s) and is discretized by Euler's
rule, as the other two controller plants are. The held-out quality is the plant's
``LinearPlant.quality``: the optimal closed-loop quadratic cost over a random
initial deviation of all three states, ``x0 ~ N(0, I)``, divided by the cost of
the gain in hand, zero when the closed loop is unstable. The loop never sees it.
What the roles see is one manoeuvre, a 10 degree course change in a steady beam
wind, simulated by the harness (``course_change``).

Every role is the three-gain form of its cart-pole counterpart in
``control.vector_agents`` and keeps that module's interface, so
``harness/runners/run_ship_heading.py`` drives it through the same
``harness.core.mechanisms.run_loop``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from harness.models.ollama import OllamaError
from harness.benchmarks.control.llm_agents import SYSTEM, _fmt
from harness.benchmarks.control.plant import LinearPlant

Gain = Tuple[float, float, float]
NAMES = ("k1", "k2", "k3")

DT = 0.5  # seconds per sample


def ship_heading(dt: float = DT, K: float = 0.25, T: float = 10.0,
                 w_rate: float = 1.0, w_integral: float = 0.01,
                 r: float = 1.0) -> LinearPlant:
    """Nomoto first-order yaw model with integral action, Euler-discretized.

    ``K = 0.25`` per second and ``T = 10`` s are the order of a small coastal
    vessel. The cost charges a degree of heading error, a degree per second of
    turn rate and a degree of rudder alike, and a degree-second of accumulated
    error a hundredth as much. The optimal gain is near (1.86, 9.03, 0.095).
    """
    Ac = np.array([[0.0, 1.0, 0.0],
                   [0.0, -1.0 / T, 0.0],
                   [1.0, 0.0, 0.0]])
    Bc = np.array([[0.0], [K / T], [0.0]])
    A = np.eye(3) + dt * Ac
    B = dt * Bc
    Q = np.diag([1.0, w_rate, w_integral])
    R = np.array([[r]])
    return LinearPlant(A, B, Q, R, name="ship_heading")


# The one starting gain, fixed before any loop ran: a sluggish autopilot that
# drifts onto the new heading, q_0 = 0.090, every gain nonzero so the loader's
# per-coordinate scale is defined.
SHIP_START: Gain = (0.3, 1.5, 0.01)

SCENARIO = """You are tuning the autopilot that steers a ship.

The ship is holding a course across open water when the officer of the watch
orders a new heading 10 degrees to starboard. A steady wind on the beam keeps
pushing the bow off course. The autopilot has to swing the ship onto the new
heading and hold it there against the wind.

Twice a second the autopilot looks at three things:

  * the heading error: how far the ship's heading is from the ordered heading,
    in degrees
  * the turn rate: how fast the heading is changing, in degrees per second
  * the accumulated heading error: the running total of the heading error over
    time, in degree-seconds, which grows the longer the ship stays off the
    ordered heading

and sets the rudder angle, in degrees:

    rudder = -(k1 * heading_error + k2 * turn_rate + k3 * accumulated_heading_error)

k1 answers the heading error right now. Raise it and the rudder swings the ship
toward the ordered heading harder and sooner.

k2 answers the turn rate. A ship is slow to start turning and slow to stop, so
without it the ship swings past the ordered heading. Raise it and the rudder
checks the swing earlier.

k3 answers how long the ship has been off the ordered heading. Without it the
wind would hold the ship a little off course for good. Raise it and that
leftover error closes faster.

Set the gains too low and the ship wanders slowly onto the new heading and
drifts off it with the wind. Set some too high and the ship swings past the
heading, back again, and beyond a point those swings grow instead of dying away.
The rudder angles asked for also matter: hard rudder slows the ship and wears
out the steering gear."""

# Strings that must never appear in a prompt. The digits are the leading digits
# of the optimal gain and the optimal cost of ``ship_heading()``; the words are
# the names by which the harness knows the plant and its scoring.
BANNED = ("1.856", "9.028", "0.0945", "810.7", "quality", "optimal", "J*",
          "Riccati", "spectral radius", "LQR", "linear-quadratic", "cost",
          "weight", "eigenvalue", "state matrix", "closed-loop matrix",
          "pole placement", "Nomoto", "time constant")


def assert_no_leak(text: str) -> None:
    low = text.lower()
    for bad in BANNED:
        if bad.lower() in low:
            raise AssertionError(
                f"prompt carries held-out information {bad!r}. The true quality, "
                f"the optimal gain and the cost are held out from every role.")


def _gain_lines(gain: Sequence[float]) -> str:
    return ", ".join(f"{n} = {_fmt(v)}" for n, v in zip(NAMES, gain))


class ShipOracle:
    """The held-out scorer. Called by the harness only, after a gain is fixed."""

    def __init__(self, plant):
        self.plant = plant
        self.calls = 0

    def score(self, gain: Sequence[float]) -> float:
        self.calls += 1
        return float(self.plant.quality(np.array([list(gain)], dtype=float)))

    def manifest(self) -> dict:
        return {"plant": self.plant.name,
                "optimal_gain": self.plant.optimal_gain().tolist()}


def course_change(plant, gain: Sequence[float], change_deg: float = 10.0,
                  wind_deg: float = 5.0, horizon: int = 600) -> dict:
    """Closed-loop response to a 10 degree course change, computed by the harness.

    Evidence and not the true quality, the analogue of a sea trial an officer
    could watch: the ship starts ``change_deg`` degrees off the ordered heading,
    not turning, with no accumulated error, and a steady beam wind pushes the bow
    away from the new heading with the yaw moment of ``wind_deg`` degrees of
    rudder for the whole drive, so the accumulated-error gain has to build up the
    rudder that holds the ship against it. The drive records the settling time
    (the end of the last sample outside a band of 5 percent of the change), the
    overshoot past the ordered heading and the largest rudder angle the
    autopilot commanded, over ``horizon`` samples (300 s).
    """
    K = np.array([list(gain)], dtype=float)
    if not plant.is_stable(K):
        return {"settle_s": horizon * DT, "overshoot_deg": float("inf"),
                "peak_rudder": float("inf"), "stable": False}
    Ac = plant.closed_loop(K)
    push = plant.B[:, 0] * wind_deg
    x = np.array([change_deg, 0.0, 0.0])
    band = 0.05 * change_deg
    peak_u, over, last_out = 0.0, 0.0, -1
    for t in range(horizon):
        u = float(-(K @ x)[0])
        peak_u = max(peak_u, abs(u))
        x = Ac @ x + push
        over = min(over, float(x[0]))
        if abs(x[0]) >= band:
            last_out = t
    return {"settle_s": (last_out + 2) * DT, "overshoot_deg": abs(over),
            "peak_rudder": peak_u, "stable": True}


def _render_response(r: dict) -> str:
    if not r["stable"]:
        return ("the ship swings ever wider past the heading, the swings never "
                "die away")
    return (f"settles in {r['settle_s']:.1f} s, overshoots by "
            f"{r['overshoot_deg']:.2f} degrees, peak rudder "
            f"{r['peak_rudder']:.1f} degrees")


RESPONSE_HEAD = ("Simulated response to a 10 degree course change in a steady beam "
                 "wind, computed independently")


@dataclass
class ShipGenerator:
    """Proposes one revised setting. Never sees the true quality.

    ``max_factor`` is the step bound of the inspector loop, as in
    ``control.llm_agents.HillGenerator``: no gain may be multiplied or divided by
    more than the factor in one round, the fixer is told so and the harness
    clamps whatever comes back.
    """

    client: Any
    start: Gain = SHIP_START
    log: Optional[List[dict]] = field(default=None, repr=False)
    max_factor: Optional[float] = None
    last_raw: Optional[List[float]] = None
    last_clamped: Optional[bool] = None
    n_clamped: int = 0

    def initial(self) -> Gain:
        return self.start

    def prompt(self, current: Sequence[float], instruction: Optional[str] = None) -> str:
        head = f"{SCENARIO}\n\nCurrent setting: {_gain_lines(current)}\n\n"
        answer = 'Answer with exactly {"k1": <number>, "k2": <number>, "k3": <number>}'
        if instruction:
            body = (head + "A reviewer has looked at this setting and says:\n"
                    f"  {instruction}\n\n"
                    "Carry that out. Propose the revised setting.\n")
            if self.max_factor:
                f = self.max_factor
                c = list(current)
                body += (
                    f"One step at a time: you may not multiply or divide any "
                    f"gain by more than {_fmt(f)} in this step, so k1 must stay "
                    f"between {_fmt(c[0] / f)} and {_fmt(c[0] * f)}, k2 between "
                    f"{_fmt(c[1] / f)} and {_fmt(c[1] * f)}, and k3 between "
                    f"{_fmt(c[2] / f)} and {_fmt(c[2] * f)}. Choose where inside "
                    f"that range the reviewer's wording puts you.\n")
            return body + answer
        return head + "Propose one revised setting.\n" + answer

    def _clamp(self, current: Sequence[float], proposed: Sequence[float]) -> Gain:
        if not self.max_factor:
            self.last_clamped = False
            return tuple(float(v) for v in proposed)  # type: ignore[return-value]
        out, hit = [], False
        for cur, new in zip(current, proposed):
            if cur > 0:
                v = min(max(float(new), cur / self.max_factor), cur * self.max_factor)
            else:
                v = float(new)
            hit = hit or v != new
            out.append(float(v))
        self.last_clamped = hit
        self.n_clamped += int(hit)
        return tuple(out)  # type: ignore[return-value]

    def propose(self, current: Sequence[float], instruction: Optional[str] = None) -> Gain:
        user = self.prompt(current, instruction)
        assert_no_leak(user)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=list(NAMES))
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        try:
            vals = [float(obj[n]) for n in NAMES]
        except (TypeError, ValueError) as exc:
            raise OllamaError(f"generator returned a non-numeric gain {obj!r}") from exc
        if not all(np.isfinite(v) for v in vals):
            raise OllamaError(f"generator returned non-finite gain {vals}")
        self.last_raw = vals
        return self._clamp(current, vals)


@dataclass
class ShipEvaluator:
    """Accepts or rejects a proposed setting from the evidence alone.

    ``evidence`` is ``"gains"`` for the two settings alone, ``"response"`` to add
    the simulated course change of both, or ``"response_only"`` to show the
    simulation and withhold the gains.
    """

    client: Any
    plant: Any
    evidence: str = "response"
    care: bool = False
    name: str = "evaluator"
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Sequence[float], proposal: Sequence[float]) -> str:
        body = f"{SCENARIO}\n\n"
        if self.evidence != "response_only":
            body += (f"Current setting:  {_gain_lines(current)}\n"
                     f"Proposed setting: {_gain_lines(proposal)}\n")
        if self.evidence in ("response", "response_only"):
            a = course_change(self.plant, current)
            b = course_change(self.plant, proposal)
            body += (f"\n{RESPONSE_HEAD}:\n"
                     f"  current setting:  {_render_response(a)}\n"
                     f"  proposed setting: {_render_response(b)}\n")
        body += ("\nAccept the proposed setting only if it would bring the ship "
                 "onto the ordered heading and hold it there better overall, "
                 "counting how quickly the heading settles, how far the ship "
                 "swings past it, and how much rudder is used.\n")
        if self.care:
            body += ("Think through the effect of each gain on settling, on "
                     "overshoot and on stability before deciding.\n")
        body += 'Answer with exactly {"accept": true} or {"accept": false}'
        return body

    def __call__(self, current: Sequence[float], proposal: Sequence[float],
                 q_before: float) -> bool:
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


MAGNITUDES = ("slightly", "moderately", "substantially")


@dataclass
class ShipInspector:
    """Names the gain most in need of change, the direction and how far.

    Sees only the current setting and its simulated course change, never a
    proposal, and rejects nothing. The harness renders the closed vocabulary
    into one sentence for the fixer.
    """

    client: Any
    plant: Any
    name: str = "inspector"
    evidence: str = "response"
    log: Optional[List[dict]] = field(default=None, repr=False)
    leak_refusals: int = 0
    last_choice: Optional[dict] = None

    def prompt(self, current: Sequence[float], retry: bool = False) -> str:
        body = f"{SCENARIO}\n\nCurrent setting: {_gain_lines(current)}\n"
        if self.evidence == "response":
            r = course_change(self.plant, current)
            body += f"\n{RESPONSE_HEAD}: {_render_response(r)}\n"
        body += ("\nYou inspect this setting for the engineer who will change it. "
                 "Name the one gain most in need of change, which way to move "
                 "it, and how far. Do not give a number.\n")
        if retry:
            body += "Use only the words offered below and nothing else.\n"
        body += ('Answer with exactly {"gain": "k1" or "k2" or "k3", '
                 '"direction": "increase" or "decrease", "magnitude": "slightly" '
                 'or "moderately" or "substantially"}')
        return body

    def inspect(self, current: Sequence[float]) -> Optional[str]:
        for retry in (False, True):
            user = self.prompt(current, retry=retry)
            assert_no_leak(user)
            obj, reply = self.client.chat_json(
                SYSTEM, user, required_keys=["gain", "direction", "magnitude"])
            if self.log is not None:
                self.log.append({"role": "evaluator", "system": SYSTEM,
                                 "user": user, "reply": reply,
                                 "client": self.client})
            text = self._render(obj)
            if text:
                return text
        return None

    def _render(self, obj: dict) -> str:
        g = str(obj.get("gain") or "").strip().lower()
        d = str(obj.get("direction") or "").strip().lower()
        m = str(obj.get("magnitude") or "").strip().lower()
        if g not in NAMES or d not in ("increase", "decrease") or m not in MAGNITUDES:
            self.last_choice = None
            return ""
        self.last_choice = {"gain": g, "direction": d, "magnitude": m}
        return f"{d.capitalize()} {g} {m}."


@dataclass
class ShipSimGate:
    """A gate that simulates the course change and keeps the setting that scores
    better on its own criterion, which is not the held-out quality.

    ``full`` counts the settling time, the overshoot and the peak rudder angle.
    ``narrow`` drops the rudder, so it keeps a setting that settles a little
    sooner by using much harder rudder, which the held-out quality charges for.
    The reference scales, one unit of bad each, were set before any loop ran
    from what an officer of the watch would notice: twenty seconds to settle,
    two degrees of overshoot and ten degrees of rudder.
    """

    plant: Any
    criterion: str = "full"
    log: Optional[List[dict]] = field(default=None, repr=False)

    SETTLE_REF = 20.0     # seconds
    OVERSHOOT_REF = 2.0   # degrees
    RUDDER_REF = 10.0     # degrees

    def observe(self, gain: Sequence[float]) -> dict:
        return course_change(self.plant, gain)

    def badness(self, r: dict) -> float:
        if not r["stable"]:
            return float("inf")
        b = r["settle_s"] / self.SETTLE_REF + r["overshoot_deg"] / self.OVERSHOOT_REF
        if self.criterion == "full":
            b += r["peak_rudder"] / self.RUDDER_REF
        return b

    def __call__(self, current: Sequence[float], proposal: Sequence[float],
                 q_before: float) -> bool:
        a, b = self.observe(current), self.observe(proposal)
        keep = self.badness(b) < self.badness(a)
        if self.log is not None:
            self.log.append({
                "role": f"sim-gate/{self.criterion}", "system": "", "reply": None,
                "accepted": bool(keep),
                "badness_current": self.badness(a), "badness_proposed": self.badness(b),
                "user": (f"current: {_render_response(a)}\n"
                         f"proposed: {_render_response(b)}")})
        return keep
