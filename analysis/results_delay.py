"""The delay from settling to the stop against the bound of Theorem 3(ii).

For every loop that LoopStop stops after its settling round, the delay is the
stop round minus the settling round, and the bound is (Lam* + kappa)/(kappa(p) - 1)
at the demonstrated peak p the loop had reached when it was stopped, which is D
at or above the cap. Loops are split at the cap, since there the bound is the
tolerated delay itself. The bound is on the expectation, so the comparison is
between mean delay and mean bound within each group. Output: results/analysis/delay.json.
"""
import json, os
import numpy as np
import paths
from loopstop import detect
import data, results as R

FAMILIES = [("control", data.PRIMARY), ("cartpole", data.CARTPOLE),
            ("arc", data.ARC), ("codehard", data.CODE_PILOT), ("mlab", data.MLAB_HAIKU)]


def main():
    mem, D = R.ALG["mem"], R.ALG["delay"]
    s = detect.settings_from(mem, D); kappa, thr = s["kappa"], s["thresh"]; rho = mem / 2.0
    cap = 1 + (kappa - 1) / rho
    def bound(p):
        kp = min(kappa, 1 + rho * (p - 1))
        return (thr + kappa) / (kp - 1) if kp > 1 else float("inf")
    out = {"cap": cap, "D": D}
    for name, g in FAMILIES:
        T = data.load(g, dim=256); groups = {"at_cap": [], "below_cap": []}; n_after = 0
        for t in T:
            st = R.settling_round(t["q"])
            fired, tr = R.alg(t, trace=True); fired = min(fired, len(t["q"]) - 1)
            if st is None or fired <= st:
                continue
            n_after += 1
            p = float(tr[min(fired, len(tr)) - 1][1])
            groups["at_cap" if p >= cap - 1e-9 else "below_cap"].append((fired - st, bound(p)))
        rec = {"loops": len(T), "stopped_after_settling": n_after}
        for k, rows in groups.items():
            a = np.array(rows, float) if rows else np.zeros((0, 2))
            fin = a[np.isfinite(a[:, 1])] if len(a) else a
            rec[k] = dict(n=int(len(a)), mean_delay=float(a[:, 0].mean()) if len(a) else None,
                          median_delay=float(np.median(a[:, 0])) if len(a) else None,
                          mean_bound=float(fin[:, 1].mean()) if len(fin) else None,
                          n_bound_finite=int(len(fin)))
        out[name] = rec
        print(name, json.dumps(rec))
    paths.save_json(out, os.path.join(R.OUT, "delay.json"), indent=1)


if __name__ == "__main__":
    main()
