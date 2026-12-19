"""Real linear-quadratic control plants: the held-out oracle's ground truth.

A plant is a discrete-time linear system ``x_{t+1} = A x + B u`` with quadratic
cost weights ``Q, R``. For such a system the *optimal* controller and its cost are
known analytically (the discrete algebraic Riccati equation, DARE), so we get a
genuine, uncontaminated, partial-credit oracle:

    quality(K) = clip( J* / J(K), 0, 1 )

where ``J(K)`` is the closed-loop cost of the linear feedback ``u = -K x`` averaged
over ``x0 ~ N(0, I)`` (i.e. ``trace`` of the cost-to-go), ``J*`` is the optimal
(Riccati) cost, and an *unstable* controller has ``J = inf`` so ``quality = 0``.
Quality is 1 at the optimum and degrades continuously toward 0 --- exactly the
continuous ``q`` the theory wants, with a hard cliff at the stability boundary.

Everything is numpy-only. Because plants can be sampled at random, the oracle
cannot have leaked into any model's training data --- the oracle-independence
threat that dogs SWE-bench is sidestepped by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearPlant:
    A: np.ndarray            # (n, n) state transition
    B: np.ndarray            # (n, m) input matrix
    Q: np.ndarray            # (n, n) state cost, PSD
    R: np.ndarray            # (m, m) input cost, PD
    name: str = "plant"

    # -- basic dimensions -------------------------------------------------- #
    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def m(self) -> int:
        return self.B.shape[1]

    # -- optimal (Riccati) solution --------------------------------------- #
    def dare(self, iters: int = 500, tol: float = 1e-11):
        """Solve the discrete algebraic Riccati equation by iteration.

        Returns ``(P*, K*)``: the optimal cost-to-go matrix and optimal gain."""
        A, B, Q, R = self.A, self.B, self.Q, self.R
        P = Q.copy()
        for _ in range(iters):
            BtPB = B.T @ P @ B + R
            K = np.linalg.solve(BtPB, B.T @ P @ A)
            Pn = Q + A.T @ P @ A - A.T @ P @ B @ K
            if np.max(np.abs(Pn - P)) < tol:
                P = Pn
                break
            P = Pn
        BtPB = B.T @ P @ B + R
        Kstar = np.linalg.solve(BtPB, B.T @ P @ A)
        return P, Kstar

    def optimal_gain(self) -> np.ndarray:
        return self.dare()[1]

    def optimal_cost(self) -> float:
        P, _ = self.dare()
        return float(np.trace(P))

    # -- closed-loop analysis for an arbitrary gain ----------------------- #
    def closed_loop(self, K: np.ndarray) -> np.ndarray:
        return self.A - self.B @ K

    def spectral_radius(self, K: np.ndarray) -> float:
        """Largest closed-loop eigenvalue magnitude. ``< 1`` iff stable."""
        Ac = self.closed_loop(K)
        return float(np.max(np.abs(np.linalg.eigvals(Ac))))

    def is_stable(self, K: np.ndarray, margin: float = 1e-6) -> bool:
        return self.spectral_radius(K) < 1.0 - margin

    def cost(self, K: np.ndarray) -> float:
        """Closed-loop LQ cost ``E_{x0~N(0,I)}[ sum x'Qx + u'Ru ]`` = trace(P_K).

        Solves the discrete Lyapunov equation ``P_K = S + Ac' P_K Ac`` with
        ``S = Q + K'RK``. Returns ``inf`` for an unstable controller."""
        if not self.is_stable(K):
            return float("inf")
        Ac = self.closed_loop(K)
        S = self.Q + K.T @ self.R @ K
        n = self.n
        # (I - Ac' (x) Ac') vec(P) = vec(S)
        kron = np.kron(Ac.T, Ac.T)
        M = np.eye(n * n) - kron
        try:
            vecP = np.linalg.solve(M, S.reshape(-1))
        except np.linalg.LinAlgError:
            return float("inf")
        P = vecP.reshape(n, n)
        c = float(np.trace(P))
        return c if np.isfinite(c) and c > 0 else float("inf")

    def quality(self, K: np.ndarray) -> float:
        """Partial-credit oracle score in [0, 1]: 1 at the optimum, 0 if unstable."""
        Jk = self.cost(K)
        if not np.isfinite(Jk):
            return 0.0
        Jstar = self.optimal_cost()
        return float(np.clip(Jstar / Jk, 0.0, 1.0))


# --------------------------------------------------------------------------- #
# Canonical and random plants                                                  #
# --------------------------------------------------------------------------- #
def double_integrator(dt: float = 0.1, r: float = 0.1) -> LinearPlant:
    """A point mass: position/velocity, force input. The textbook plant."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt * dt], [dt]])
    Q = np.eye(2)
    R = np.array([[r]])
    return LinearPlant(A, B, Q, R, name="double_integrator")


def cartpole(dt: float = 0.05) -> LinearPlant:
    """Cart-pole linearized about the upright equilibrium (4 states, 1 input).

    States (x, xdot, theta, thetadot); input is the cart force. Parameters are
    the usual cart mass 1.0, pole mass 0.1, pole half-length 0.5, g = 9.81."""
    g, mc, mp, l = 9.81, 1.0, 0.1, 0.5
    # continuous-time linearization about upright
    Ac = np.array([
        [0, 1, 0, 0],
        [0, 0, (mp * g) / mc, 0],
        [0, 0, 0, 1],
        [0, 0, (mc + mp) * g / (mc * l), 0],
    ])
    Bc = np.array([[0.0], [1.0 / mc], [0.0], [1.0 / (mc * l)]])
    # Euler discretization
    A = np.eye(4) + dt * Ac
    B = dt * Bc
    Q = np.diag([1.0, 1.0, 10.0, 1.0])
    R = np.array([[0.1]])
    return LinearPlant(A, B, Q, R, name="cartpole")


def random_linear(n: int = 3, m: int = 1, spectral: float = 1.1,
                  seed: int = 0) -> LinearPlant:
    """A randomly sampled (open-loop-unstable, controllable) linear plant.

    Random plants make the oracle provably uncontaminated: the optimal controller
    is computed on the fly and cannot have been memorized by any model."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    # scale so the open-loop spectral radius is `spectral` (make it a real problem)
    A = A * (spectral / np.max(np.abs(np.linalg.eigvals(A))))
    B = rng.standard_normal((n, m))
    Q = np.eye(n)
    R = np.eye(m)
    return LinearPlant(A, B, Q, R, name=f"random_n{n}_seed{seed}")


def hill_cruise(dt: float = 0.1, mass: float = 1500.0, drag: float = 50.0,
                w_integral: float = 0.25, r: float = 0.1) -> LinearPlant:
    """Cruise control holding a set speed on a long hill.

    The scenario the agent is told about in words, with no matrices. A car holds
    a set speed on a slope. The controller sees how far the speed is from the set
    speed and a running total of that error, and commands an acceleration

        acceleration = -(k1 * speed_error + k2 * accumulated_speed_error)

    The running total is what lets a constant grade be rejected without a
    permanent speed offset, which is why the plant needs two states rather than
    one. The constant grade itself is a disturbance and does not enter ``A`` or
    ``B``, so tuning the gain is exactly the LQR problem below.

    State is ``[speed error in m/s, accumulated speed error in m]`` and the input
    is a commanded acceleration in m/s^2, so the gains come out human-scale, near
    ``[3.1, 1.3]`` at the optimum, and both failure modes are reachable. Too small
    a gain is sluggish and too large a gain oscillates and eventually destabilises
    the loop, which is what gives the generator a way to propose declining changes
    and makes the evaluator's admitted harm measurable.
    """
    bm = drag / mass
    A = np.array([[1.0 - dt * bm, 0.0], [dt, 1.0]])
    B = np.array([[dt], [0.0]])
    Q = np.diag([1.0, w_integral])
    R = np.array([[r]])
    return LinearPlant(A, B, Q, R, name="hill_cruise")


# Ranges for the randomised family. Each is a car and a cost anybody might have,
# and none is announced to either role, which is told the same scenario in words
# whatever plant it is on.
HILL_RANGES = {"mass": (900.0, 2500.0), "drag": (20.0, 120.0),
               "w_integral": (-1.2, 0.3), "r": (-1.7, -0.3)}


def hill_cruise_sampled(seed: int) -> LinearPlant:
    """One draw from the cruise-control family, reproducible from ``seed``.

    A single fixed plant makes a level name a single artifact: with the optimum
    pinned at (3.137, 1.322), quality 0.57 is always the gain (0.8, 0.4) in the
    same relation to the same optimum, so a curve measured across levels is a walk
    through one particular set of gains rather than an average over each level
    set. Drawing a plant per seed restores the average, which is what
    ``rho_G(q)`` is supposed to be.

    It does not, and is not meant to, remove a generator's fixed beliefs about the
    artifact: 98% of plants in this family want an integral gain above 0.5, so a
    model that will not propose one is wrong on nearly all of them. What it does
    is move where that belief binds, so the barrier lands at a different level in
    every seed instead of at one level in all of them.
    """
    rng = np.random.default_rng(seed)
    lo, hi = HILL_RANGES["mass"];       mass = float(rng.uniform(lo, hi))
    lo, hi = HILL_RANGES["drag"];       drag = float(rng.uniform(lo, hi))
    lo, hi = HILL_RANGES["w_integral"]; w = float(10.0 ** rng.uniform(lo, hi))
    lo, hi = HILL_RANGES["r"];          r = float(10.0 ** rng.uniform(lo, hi))
    p = hill_cruise(mass=mass, drag=drag, w_integral=w, r=r)
    p.name = f"hill_cruise[seed={seed}]"
    return p
