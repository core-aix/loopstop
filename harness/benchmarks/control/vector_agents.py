"""LLM generator, evaluator, inspector and simulated gate for the cart-pole task.

The controller families. The artifact is a vector of
four gains instead of the two of the hill task, and every role is the vector
form of its counterpart in ``control.llm_agents``. The model is given the
scenario in words, so no matrix, no weight, no optimal gain and no quality ever
reaches a prompt, and ``assert_no_leak`` pins that.

The payload passed around the loop is a plain tuple of four floats, and the
oracle is ``LinearPlant.quality``, which the harness alone calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from harness.models.ollama import OllamaError
from harness.benchmarks.control.llm_agents import SYSTEM, _fmt

Gain = Tuple[float, float, float, float]
NAMES = ("k1", "k2", "k3", "k4")

SCENARIO = """You are tuning the controller that balances a pole upright on a motorized cart.

The pole is hinged on top of the cart and falls over unless the cart moves under
it. The cart runs on a straight track. When the pole is knocked a few degrees
off upright, the controller has to bring the pole back to vertical and the cart
back to the middle of the track, and hold both there.

Twenty times a second the controller looks at four things:

  * the cart's position: how far it sits from the middle of the track, in metres
  * the cart's speed, in metres per second
  * the pole's tilt: how far it leans from upright, in radians
  * the pole's tilt rate: how fast the lean is changing, in radians per second

and asks for a force on the cart, in newtons:

    force = -(k1 * position + k2 * speed + k3 * tilt + k4 * tilt_rate)

k3 and k4 answer the pole. Raise them and the cart moves under a leaning pole
harder and sooner. k1 and k2 answer the cart. Because the cart has to move away
from the middle first to catch the pole, a controller of this kind has k1 and k2
negative and k3 and k4 positive, and the size of each gain is what tuning sets.

Set the gains too low and the pole falls. Set some too high and the cart
overshoots and the pole swings from side to side, and beyond a point those swings
grow instead of dying away. The forces asked for also matter: a setting that
recovers quickly by demanding a very hard push is hard on the motor."""

# Strings that must never appear in a prompt. The optimal gain, the cost and the
# machinery that produced them are the true quality in disguise. The digits are
# the leading digits of the optimal gain of ``control.plant.cartpole``.
BANNED = ("2.219", "4.241", "38.62", "8.697", "749.8", "quality", "optimal",
          "J*", "Riccati", "spectral radius", "LQR", "linear-quadratic", "cost",
          "weight", "eigenvalue", "state matrix", "closed-loop matrix",
          "pole placement", "mass", "half-length", "9.81")


def assert_no_leak(text: str) -> None:
    low = text.lower()
    for bad in BANNED:
        if bad.lower() in low:
            raise AssertionError(
                f"prompt carries held-out information {bad!r}. The true quality, "
                f"the optimal gain and the cost are held out from every role.")


def _gain_lines(gain: Sequence[float]) -> str:
    return ", ".join(f"{n} = {_fmt(v)}" for n, v in zip(NAMES, gain))


class CartOracle:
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


def tilt_response(plant, gain: Sequence[float], tilt_deg: float = 5.0,
                  horizon: int = 400) -> dict:
    """Closed-loop response to a pole tilt, computed by the harness.

    Evidence and not the true quality. It is the analogue of a test run an
    engineer could watch: the pole is knocked ``tilt_deg`` degrees off upright
    with the cart at rest in the middle, and the drive records how long the
    system takes to come back, how far the cart travelled and the hardest push.
    """
    K = np.array([list(gain)], dtype=float)
    theta0 = np.deg2rad(tilt_deg)
    x = np.array([0.0, 0.0, theta0, 0.0])
    if not plant.is_stable(K):
        return {"settle_s": horizon * 0.05, "cart_travel_m": float("inf"),
                "peak_force": float("inf"), "stable": False}
    Ac = plant.closed_loop(K)
    peak_u, travel, settle = 0.0, 0.0, None
    dt = 0.05
    for t in range(horizon):
        u = float(-(K @ x)[0])
        peak_u = max(peak_u, abs(u))
        x = Ac @ x
        travel = max(travel, abs(float(x[0])))
        if settle is None and abs(x[2]) < 0.05 * theta0 and abs(x[0]) < 0.05:
            settle = (t + 1) * dt
    return {"settle_s": settle if settle is not None else horizon * dt,
            "cart_travel_m": travel, "peak_force": peak_u, "stable": True}


def _render_response(r: dict) -> str:
    if not r["stable"]:
        return "the pole falls and the cart runs away, the drive never recovers"
    return (f"recovers in {r['settle_s']:.1f} s, the cart travels "
            f"{r['cart_travel_m']:.2f} m, peak force {r['peak_force']:.1f} N")


@dataclass
class CartGenerator:
    """Proposes one revised setting. Never sees the true quality.

    ``max_factor`` is the step bound of ``control.llm_agents.HillGenerator``,
    applied to the magnitude of each gain: no gain's magnitude may be multiplied
    or divided by more than the factor in one round, and the sign is the
    fixer's own choice. The harness clamps whatever comes back, so the bound
    holds even when the model ignores it.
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
                  '"k3": <number>, "k4": <number>}')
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
class CartEvaluator:
    """Accepts or rejects a proposed setting from the evidence alone.

    ``evidence`` is ``"gains"`` for the two settings alone, ``"response"`` to add
    the simulated tilt response of both, or ``"response_only"`` to show the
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
            a = tilt_response(self.plant, current)
            b = tilt_response(self.plant, proposal)
            body += ("\nSimulated response to a 5 degree knock of the pole, "
                     "computed independently:\n"
                     f"  current setting:  {_render_response(a)}\n"
                     f"  proposed setting: {_render_response(b)}\n")
        body += ("\nAccept the proposed setting only if it would balance the pole "
                 "and hold the cart in the middle better overall, counting how "
                 "quickly the system recovers, how far the cart travels, and "
                 "how much force is used.\n")
        if self.care:
            body += ("Think through the effect of each gain on recovery, on "
                     "oscillation and on stability before deciding.\n")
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
class CartInspector:
    """Names the gain most in need of change, the direction and how far.

    Sees only the current setting and its simulated response, never a proposal,
    and rejects nothing. The harness renders the closed vocabulary into one
    sentence for the fixer, so the fixer's prompt is leak-free by construction.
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
            r = tilt_response(self.plant, current)
            body += ("\nSimulated response to a 5 degree knock of the pole, "
                     f"computed independently: {_render_response(r)}\n")
        body += ("\nYou inspect this setting for the engineer who will change it. "
                 "Name the one gain most in need of change, which way to move "
                 "its size, and how far. Do not give a number.\n")
        if retry:
            body += "Use only the words offered below and nothing else.\n"
        body += ('Answer with exactly {"gain": "k1" or "k2" or "k3" or "k4", '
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
class CartSimGate:
    """A gate that simulates the tilt response and keeps the setting that scores
    better on its own criterion, which is not the held-out quality.

    ``full`` counts recovery time, cart travel and peak force. ``narrow`` drops
    the peak force, so it is coarser than what the loop is graded on.
    """

    plant: Any
    criterion: str = "full"
    log: Optional[List[dict]] = field(default=None, repr=False)

    SETTLE_REF = 2.0      # seconds
    TRAVEL_REF = 0.25     # metres
    FORCE_REF = 3.0       # newtons

    def observe(self, gain: Sequence[float]) -> dict:
        return tilt_response(self.plant, gain)

    def badness(self, r: dict) -> float:
        if not r["stable"]:
            return float("inf")
        b = r["settle_s"] / self.SETTLE_REF + r["cart_travel_m"] / self.TRAVEL_REF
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
