"""A smoke test of the sketch and of LoopStop that runs in seconds on a CPU.

It needs no experiment data. Run from the root of the repository:

    python3 smoke_test.py

Every check is a property the paper states, tested on small synthetic inputs:

  1. detect.settings_from(5, 4) gives the constants of Algorithm 1 at the paper's
     setting, a memory of 5 changes and a tolerated delay of 4 rounds: lam = 2/3,
     kappa = 3, Lambda* = 5, the warm-up at the 5th change (and rho = 5/2 by convention).
  2. The sketch update of a round is the sketch of that round's edit: an unchanged
     artifact has a zero update, and the update of an edit does not depend on the text
     around it (with the size normalization off).
  3. The update is additive along a path: the accumulated path of a text artifact is
     the difference of the sketches when nothing is carried elsewhere.
  4. On a path whose updates share no direction, the coherence of the changes has
     mean close to the closed formula of Theorem 2, (1 - lam) / (1 + lam).
  5. LoopStop stops a loop that first changes in one direction and then wanders
     within a tolerated delay of the change of regime; it never stops a loop that
     keeps changing in one direction; and a loop that never changes is stopped at
     2 Lambda* D = 40 rounds by the pre-warm-up evidence.
  6. LoopStop never touches the quality: the stop is the same under q and under 1 - q.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loopstop import detect, sketch   # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok = ok and bool(cond)
    print(f"  [{'ok' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


print("1. the constants of Algorithm 1 from the two settings")
s = detect.settings_from(5, 4)
check("lam = 2/3", abs(s["lam"] - 2 / 3) < 1e-12, f"lam = {s['lam']:.4f}")
check("kappa = 3", s["kappa"] == 3.0)
check("Lambda* = 5", s["thresh"] == 5.0)
check("warm-up of 5 changes", s["warm"] == 5)

print("2. the update is the sketch of the edit")
a = "def f(x):\n    return x + 1\n"
b = "def f(x):\n    return x + 2\n"
zero = sketch.update(a, a, 1, kind="text")
check("an unchanged artifact has a zero update", np.allclose(zero, 0.0))
u1 = sketch.update(a, b, 1, kind="text", normalize=False)
u2 = sketch.update("import os\n" + a + "print(f(3))\n", "import os\n" + b + "print(f(3))\n", 1,
                 kind="text", normalize=False)
check("the update of an edit does not depend on the unchanged text around it", np.allclose(u1, u2),
      f"max difference {np.abs(u1 - u2).max():.2e}")
check("the update is non-zero for a real edit", np.linalg.norm(u1) > 0)

print("3. the path accumulates the updates")
texts = [a, b, b.replace("x + 2", "x * 2"), b.replace("x + 2", "x * 2") + "y = 1\n"]
x = sketch.path(texts, dim=256, kind="text", normalize=False)
direct = np.array([sketch.embed(t, dim=256, kind="text", normalize=False) for t in texts])
check("with nothing carried elsewhere, the path equals the sketches up to the origin",
      np.allclose(x - x[0], direct - direct[0]), f"max difference {np.abs((x - x[0]) - (direct - direct[0])).max():.2e}")

print("4. the coherence of a directionless path sits at the closed formula")
rng = np.random.default_rng(0)
lam = s["lam"]
cs = []
for _ in range(400):
    updates = rng.standard_normal((60, 256))
    c, _ = detect.coherence(np.vstack([np.zeros(256), np.cumsum(updates, axis=0)]), lam=lam)
    cs.append(c[-1])
w = detect.rest_level(lam)
check("mean coherence within 5 percent of (1 - lam)/(1 + lam)", abs(np.mean(cs) / w - 1) < 0.05,
      f"mean {np.mean(cs):.4f}, formula {w:.4f}")

print("5. LoopStop on three synthetic loops (memory 5 changes, delay 4 rounds)")
T, m = 100, 256
direction = rng.standard_normal(m); direction /= np.linalg.norm(direction)
# a loop that changes along one direction for 30 rounds and then wanders
updates = np.vstack([3.0 * direction + 0.5 * rng.standard_normal((30, m)) / np.sqrt(m),
                   rng.standard_normal((T - 31, m)) / np.sqrt(m)])
x = np.vstack([np.zeros(m), np.cumsum(updates, axis=0)])
tr = dict(x=x, a=np.ones(T), q=np.linspace(0, 1, T))
stop = detect.adapt_stop(tr, mem=5, delay=4)
check("a loop that settles at round 30 is stopped after it, within a few rounds",
      30 <= stop <= 30 + 12, f"stopped at round {stop}")
# a loop that keeps changing in one direction
updates = 3.0 * direction + 0.5 * rng.standard_normal((T - 1, m)) / np.sqrt(m)
x = np.vstack([np.zeros(m), np.cumsum(updates, axis=0)])
tr = dict(x=x, a=np.ones(T), q=np.linspace(0, 1, T))
stop = detect.adapt_stop(tr, mem=5, delay=4)
check("a loop that keeps changing in one direction runs to the budget", stop == T - 1, f"stopped at round {stop}")
# a loop that never changes
tr = dict(x=np.zeros((T, m)), a=np.zeros(T), q=np.zeros(T))
stop = detect.adapt_stop(tr, mem=5, delay=4)
check("a loop that never changes is stopped at 2 Lambda* D = 40 rounds", stop == 40, f"stopped at round {stop}")
# the rule stops the same loop within about the delay of its last change on a
# rejected tail: five changes, then only rejections
updates = 3.0 * direction + 0.5 * rng.standard_normal((5, m)) / np.sqrt(m)
x = np.vstack([np.zeros(m), np.cumsum(updates, axis=0)])
x = np.vstack([x, np.repeat(x[-1:], T - len(x), axis=0)])
tr = dict(x=x, a=np.r_[np.ones(6), np.zeros(T - 6)], q=np.zeros(T))
stop = detect.adapt_stop(tr, mem=5, delay=4)
check("a loop whose evaluator rejects everything after five changes is stopped soon after",
      6 <= stop <= 6 + 12, f"stopped at round {stop}")

print("6. the rule is blind to the quality")
updates = np.vstack([3.0 * direction + 0.5 * rng.standard_normal((20, m)) / np.sqrt(m),
                   rng.standard_normal((T - 21, m)) / np.sqrt(m)])
x = np.vstack([np.zeros(m), np.cumsum(updates, axis=0)])
q = rng.random(T)
stop_q = detect.adapt_stop(dict(x=x, a=np.ones(T), q=q), mem=5, delay=4)
stop_flip = detect.adapt_stop(dict(x=x, a=np.ones(T), q=1 - q), mem=5, delay=4)
check("the same stop under q and under 1 - q", stop_q == stop_flip, f"round {stop_q} both times")

print("7. the published rules run on the same trajectory")
tr = dict(x=x, a=np.ones(T), q=q)
for name, fn in [("patience on rejections", lambda t: detect.patience(t, k=10)),
                 ("patience on update magnitude", lambda t: detect.update_magnitude_patience(t, k=10, rel=0.05)),
                 ("run-length filter", lambda t: detect.bocpd(t, lam=0.5, thresh=0.5))]:
    r = fn(tr)
    check(f"{name} returns a round in [0, {T - 1}]", 0 <= int(r) <= T - 1, f"round {int(r)}")

print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
