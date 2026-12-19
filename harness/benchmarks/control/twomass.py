"""The two-mass spring drive: a fourth controller family.

A motor pushes a drive cart, which moves a load cart through a spring,
the textbook two-mass-spring system (the benchmark problem of Wie and Bernstein,
"Benchmark problems for robust control design", J. Guidance, Control and Dynamics
15(5), 1992; also Franklin, Powell and Emami-Naeini, Feedback Control of Dynamic
Systems, the flexible "noncollocated" drive). With ``x1`` the drive cart's and
``x2`` the load's distance from the target,

    m1 x1'' = u - k (x1 - x2) - c (x1' - x2'),
    m2 x2'' =     k (x1 - x2) + c (x1' - x2') + d,

with ``u`` the motor force and ``d`` a steady push on the load (a slope of the
track). The controller is full-state feedback with integral action on the load,

    u = -(k1 x1 + k2 x1' + k3 x2 + k4 x2' + k5 z),        z' = x2,

five gains, all positive at a sensible setting. The force acts on the drive cart
and the quantity that matters is the load's position on the other side of the
spring, so the sensor and the actuator are not collocated: a load gain set too
high pumps the spring mode, and the loop goes unstable through the bounce of the
load and not through the drive cart. That separates this plant from the other
three controller families (a first-order speed loop, an unstable pendulum and a
first-order yaw loop), none of which has a lightly damped mode.

The loop samples ten times a second (``dt = 0.1`` s) and is discretized exactly
under a zero-order hold, since Euler's rule makes the undamped spring mode
unstable at any step. The steady push ``d`` is a disturbance and enters neither
``A`` nor ``B``, as the grade of the hill in cruise control does. The held-out
quality is ``LinearPlant.quality``: the optimal closed-loop quadratic cost over a
random initial deviation of all five states, ``x0 ~ N(0, I)``, divided by the
cost of the gain in hand, zero when the closed loop is unstable. The loop never
sees it. What the roles see is one move, the load taken one metre to a new
target against a steady push, simulated by the harness (``load_move``).

Every role is the five-gain form of its cart-pole counterpart in
``control.vector_agents`` and keeps that module's interface, so
``harness/runners/run_two_mass_spring.py`` drives it through the same
``harness.core.mechanisms.run_loop``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from harness.models.ollama import OllamaError
from harness.benchmarks.control.llm_agents import SYSTEM, _fmt
from harness.benchmarks.control.plant import LinearPlant

Gain = Tuple[float, float, float, float, float]
NAMES = ("k1", "k2", "k3", "k4", "k5")

DT = 0.1  # seconds per sample


def _expm(M: np.ndarray) -> np.ndarray:
    """Matrix exponential by scaling and squaring with a Taylor series (numpy only)."""
    norm = np.max(np.sum(np.abs(M), axis=1))
    s = max(0, int(np.ceil(np.log2(norm))) + 1) if norm > 0 else 0
    X = M / (2.0 ** s)
    E, term = np.eye(M.shape[0]), np.eye(M.shape[0])
    for i in range(1, 25):
        term = term @ X / i
        E = E + term
    for _ in range(s):
        E = E @ E
    return E


class TwoMassPlant(LinearPlant):
    """A ``LinearPlant`` with a converged, cached Riccati cost.

    The spring mode is lightly damped, so the default 500 Riccati iterations stop
    a little short; the optimum is solved once to 1e-12 and cached."""

    Bd: np.ndarray = None  # type: ignore[assignment]  # input of the steady push

    def dare(self, iters: int = 20000, tol: float = 1e-12):
        cached = getattr(self, "_dare_cache", None)
        if cached is None:
            cached = LinearPlant.dare(self, iters=iters, tol=tol)
            self._dare_cache = cached
        return cached


def two_mass(dt: float = DT, m1: float = 1.0, m2: float = 1.0, k: float = 1.0,
             c: float = 0.02, w_load: float = 10.0, r: float = 1.0) -> TwoMassPlant:
    """Two carts and a spring with integral action on the load, ZOH-discretized.

    State ``[drive position, drive speed, load position, load speed, accumulated
    load error]`` (m, m/s, m, m/s, m s), input the motor force in N. The masses
    and the spring are the unit values of the Wie and Bernstein benchmark, with a
    light damper (damping ratio 0.01) on the spring. The cost charges the load's
    distance from the target ten times as much as every other state and a newton
    of force once. The optimal gain is near (3.7, 2.9, 0.72, 3.9, 0.86).
    """
    Ac = np.zeros((5, 5))
    Ac[0, 1] = 1.0
    Ac[1, 0], Ac[1, 1], Ac[1, 2], Ac[1, 3] = -k / m1, -c / m1, k / m1, c / m1
    Ac[2, 3] = 1.0
    Ac[3, 0], Ac[3, 1], Ac[3, 2], Ac[3, 3] = k / m2, c / m2, -k / m2, -c / m2
    Ac[4, 2] = 1.0
    Bc = np.zeros((5, 2))
    Bc[1, 0] = 1.0 / m1          # motor force on the drive cart
    Bc[3, 1] = 1.0 / m2          # steady push on the load (disturbance)
    M = np.zeros((7, 7))
    M[:5, :5], M[:5, 5:] = Ac * dt, Bc * dt
    E = _expm(M)
    A, Bu, Bd = E[:5, :5], E[:5, 5:6], E[:5, 6:7]
    Q = np.diag([1.0, 1.0, w_load, 1.0, 1.0])
    R = np.array([[r]])
    p = TwoMassPlant(A, Bu, Q, R, name="two_mass")
    p.Bd = Bd
    return p


# The one starting gain, fixed before any loop ran: a soft controller that leans on
# the drive cart and barely watches the load, so the load creeps onto the target and
# rings on the spring; every gain nonzero so the loader's per-coordinate scale is
# defined. q_0 = 0.117 (cart-pole's start is at 0.117 too); the load takes about
# 170 s to settle, so the visible move reports it still short of the target.
TWOMASS_START: Gain = (0.5, 1.0, 0.05, 0.3, 0.01)

SCENARIO = """You are tuning the controller of a motor that moves a load through a spring.

A motor pushes a drive cart along a straight track. A second cart, the load, runs
on the same track and is joined to the drive cart by a spring, so the motor can
move the load only by pushing or pulling it through the spring. The job is to
bring the load to a new position on the track and hold it there. The track has a
slight slope, which pushes steadily on the load and would leave it short of the
target unless the controller makes up for it.

Ten times a second the controller looks at five things:

  * the drive cart's position: how far it is from the target, in metres
  * the drive cart's speed, in metres per second
  * the load's position: how far it is from the target, in metres
  * the load's speed, in metres per second
  * the accumulated load error: the running total of the load's distance from the
    target, in metre-seconds, which grows the longer the load stays off target

and asks the motor for a force on the drive cart, in newtons:

    force = -(k1 * drive_position + k2 * drive_speed + k3 * load_position
              + k4 * load_speed + k5 * accumulated_load_error)

k1 and k2 answer the drive cart, k3 and k4 answer the load, and k5 removes the
offset the slope would leave. A controller of this kind has all five gains
positive, and the size of each gain is what tuning sets.

The spring makes the load lag behind the drive cart and bounce on it. Set the
gains too low and the load creeps to the target and rings on the spring. Set some
too high and the load overshoots and swings back and forth, and beyond a point
those swings grow instead of dying away. The forces asked for also matter: a
setting that moves the load quickly by demanding a very hard push is hard on the
motor."""

# Strings that must never appear in a prompt. The optimal gain, the cost and the
# machinery that produced them are the true quality in disguise. The digits are
# the leading digits of the optimal gain of ``two_mass()`` (canary-checked).
BANNED = ("3.72", "2.85", "0.718", "3.92", "0.863", "quality", "optimal", "J*",
          "Riccati", "spectral radius", "LQR", "linear-quadratic", "cost",
          "weight", "eigenvalue", "state matrix", "closed-loop matrix",
          "pole placement", "mass", "stiffness", "damping ratio", "zero-order")


def assert_no_leak(text: str) -> None:
    low = text.lower()
    for bad in BANNED:
        if bad.lower() in low:
            raise AssertionError(
                f"prompt carries held-out information {bad!r}. The true quality, "
                f"the optimal gain and the cost are held out from every role.")


def _gain_lines(gain: Sequence[float]) -> str:
    return ", ".join(f"{n} = {_fmt(v)}" for n, v in zip(NAMES, gain))


class TwoMassOracle:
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


MOVE_M = 1.0        # the load is taken one metre
PUSH_N = 0.2        # the slope's steady push on the load, newtons
BAND_M = 0.02       # settled once the load stays within 2 cm of the target
HORIZON = 1200      # 120 s at ten samples a second


def load_move(plant, gain: Sequence[float], move_m: float = MOVE_M,
              push_n: float = PUSH_N, horizon: int = HORIZON) -> dict:
    """Closed-loop move of the load, computed by the harness.

    Evidence and not the true quality. Both carts start at rest one metre short
    of the target with the spring relaxed, the slope pushes the load back with a
    steady ``push_n`` newtons, and the drive records when the load stays within
    2 cm of the target, how far it overshoots, the largest stretch of the spring
    and the hardest push of the motor.
    """
    K = np.array([list(gain)], dtype=float)
    if not plant.is_stable(K):
        return {"settle_s": horizon * DT, "settled": False, "overshoot_cm": float("inf"),
                "final_cm": float("inf"),
                "stretch_cm": float("inf"), "peak_force": float("inf"), "stable": False}
    Ac = plant.closed_loop(K)
    dvec = (plant.Bd * (-push_n)).ravel()
    x = np.array([-move_m, 0.0, -move_m, 0.0, 0.0])
    peak_u, over, stretch, last_out = 0.0, 0.0, 0.0, -1
    for t in range(horizon):
        u = float(-(K @ x)[0])
        peak_u = max(peak_u, abs(u))
        x = Ac @ x + dvec
        over = max(over, float(x[2]))
        stretch = max(stretch, abs(float(x[0] - x[2])))
        if abs(x[2]) > BAND_M * move_m:
            last_out = t
    settled = last_out < horizon - 1
    return {"settle_s": (last_out + 1) * DT if settled else horizon * DT,
            "settled": bool(settled), "overshoot_cm": 100.0 * over / move_m,
            "final_cm": 100.0 * abs(float(x[2])),
            "stretch_cm": 100.0 * stretch, "peak_force": peak_u, "stable": True}


def _render_response(r: dict) -> str:
    if not r["stable"]:
        return "the load never settles: it drifts off or swings ever wider"
    head = (f"the load settles within 2 cm of the target after {r['settle_s']:.1f} s"
            if r["settled"] else
            f"the load is still {r['final_cm']:.1f} cm from the target after "
            f"{HORIZON * DT:.0f} s")
    return (f"{head}, overshoots by {r['overshoot_cm']:.1f} cm, the spring stretches "
            f"at most {r['stretch_cm']:.1f} cm, peak force {r['peak_force']:.2f} N")


MOVE_TEXT = ("Simulated move of the load 1 m to a new target against the slope, "
             "computed independently")


@dataclass
class TwoMassGenerator:
    """Proposes one revised setting. Never sees the true quality.

    ``max_factor`` is the step bound of ``control.vector_agents.CartGenerator``:
    no gain's magnitude may be multiplied or divided by more than the factor in
    one round, the harness clamps whatever comes back.
    """

    client: Any
    start: Gain
    log: Optional[List[dict]] = field(default=None, repr=False)
    max_factor: Optional[float] = None
    last_raw: Optional[List[float]] = None
    last_clamped: Optional[bool] = None
    n_clamped: int = 0

    def initial(self) -> Gain:
        return self.start

    def prompt(self, current: Sequence[float], instruction: Optional[str] = None) -> str:
        head = f"{SCENARIO}\n\nCurrent setting: {_gain_lines(current)}\n\n"
        answer = ('Answer with exactly {"k1": <number>, "k2": <number>, '
                  '"k3": <number>, "k4": <number>, "k5": <number>}')
        if instruction:
            body = (head + "A reviewer has looked at this setting and says:\n"
                    f"  {instruction}\n\n"
                    "Carry that out. Propose the revised setting.\n")
            if self.max_factor:
                bands = ", ".join(
                    f"{n} between {_fmt(abs(v) / self.max_factor)} and "
                    f"{_fmt(abs(v) * self.max_factor)} in size"
                    for n, v in zip(NAMES, current))
                body += (
                    f"One step at a time: you may not multiply or divide the "
                    f"size of any gain by more than {_fmt(self.max_factor)} in "
                    f"this step, so {bands}. Choose where inside that range the "
                    f"reviewer's wording puts you.\n")
            return body + answer
        return head + "Propose one revised setting.\n" + answer

    def _clamp(self, current: Sequence[float], proposed: Sequence[float]) -> Gain:
        if not self.max_factor:
            self.last_clamped = False
            return tuple(float(v) for v in proposed)  # type: ignore[return-value]
        out, hit = [], False
        for cur, new in zip(current, proposed):
            mag = abs(cur)
            if mag > 0:
                lo, hi = mag / self.max_factor, mag * self.max_factor
                v = float(np.sign(new) if new != 0 else 1.0) * min(max(abs(new), lo), hi)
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
class TwoMassEvaluator:
    """Accepts or rejects a proposed setting from the evidence alone."""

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
            a = load_move(self.plant, current)
            b = load_move(self.plant, proposal)
            body += (f"\n{MOVE_TEXT}:\n"
                     f"  current setting:  {_render_response(a)}\n"
                     f"  proposed setting: {_render_response(b)}\n")
        body += ("\nAccept the proposed setting only if it would bring the load to "
                 "the target and hold it there better overall, counting how "
                 "quickly the load settles, how far it overshoots and swings, and "
                 "how much force is used.\n")
        if self.care:
            body += ("Think through the effect of each gain on settling, on "
                     "swinging and on stability before deciding.\n")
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
class TwoMassInspector:
    """Names the gain most in need of change, the direction and how far.

    Sees only the current setting and its simulated move, never a proposal, and
    rejects nothing. The harness renders the closed vocabulary into one sentence
    for the fixer, so the fixer's prompt is leak-free by construction.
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
            r = load_move(self.plant, current)
            body += f"\n{MOVE_TEXT}: {_render_response(r)}\n"
        body += ("\nYou inspect this setting for the engineer who will change it. "
                 "Name the one gain most in need of change, which way to move "
                 "its size, and how far. Do not give a number.\n")
        if retry:
            body += "Use only the words offered below and nothing else.\n"
        body += ('Answer with exactly {"gain": "k1" or "k2" or "k3" or "k4" or "k5", '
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
        return f"{d.capitalize()} the size of {g} {m}."


@dataclass
class TwoMassSimGate:
    """A gate that simulates the load move and keeps the setting that scores
    better on its own criterion, which is not the held-out quality.

    ``full`` counts settling time, overshoot (and, for a load that has not
    arrived by the end of the move, its remaining distance) and peak force. ``narrow`` drops the
    peak force, so it is coarser than what the loop is graded on, as cart-pole's
    narrow criterion is.
    """

    plant: Any
    criterion: str = "full"
    log: Optional[List[dict]] = field(default=None, repr=False)

    SETTLE_REF = 10.0     # seconds
    OVERSHOOT_REF = 20.0  # centimetres
    FORCE_REF = 2.0       # newtons

    def observe(self, gain: Sequence[float]) -> dict:
        return load_move(self.plant, gain)

    def badness(self, r: dict) -> float:
        if not r["stable"]:
            return float("inf")
        b = r["settle_s"] / self.SETTLE_REF + r["overshoot_cm"] / self.OVERSHOOT_REF
        if not r["settled"]:
            # a load that has not arrived counts its remaining distance as overshoot
            b += r["final_cm"] / self.OVERSHOOT_REF
        if self.criterion == "full":
            b += r["peak_force"] / self.FORCE_REF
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
