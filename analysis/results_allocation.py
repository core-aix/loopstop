"""Where each rule spends its rounds (Figure 3): every baseline at its threshold of Table 1
and LoopStop at its setting. Each rule is scored per family and, within a family, apart on the
scenarios that apply every change (no evaluator, or an inspector, which rejects nothing) and
the scenarios whose evaluator can reject. Three scenarios show the mechanism, each as its mean quality curve with every rule's
mean stopping round and mean delivered quality: cruise control without an evaluator and
cart-pole with the 9B model evaluator, where the difference arises, and BigCodeBench-Hard
without an evaluator, where PoU delivers more than LoopStop. Output:
results/analysis/allocation.json. Run after results_extra.py (it reads the grid points).
"""
import gc, json, math, os
import numpy as np
import data, paths, results as R, results_families as F, results_extra as RB

EXAMPLES = [("control", "none-9b"), ("cartpole", "gate-9b-9b"), ("codehard", "none-9b")]


def applies_every_change(arm):
    return arm.startswith("none") or arm.startswith("inspector")


def main():
    reb = json.load(open(os.path.join(R.OUT, "extra.json")))
    pts = reb["A2_tradeoff"]["points"]
    ls = next(x for x in pts["LoopStop"] if list(x["value"]) == [R.ALG["mem"], R.ALG["delay"]])
    # every baseline at its threshold of Table 1, the same as in the main results
    fixed = json.load(open(os.path.join(R.OUT, "fixed.json")))["rules"]
    rules = {"LoopStop": None,
             "PoU": ("motion patience", fixed["patience on step size"]),
             "PoR": ("patience", fixed["patience on rejections"]),
             "RLF": ("run length filter", fixed["run-length filter"])}
    out = {"settings": {"PoU patience": fixed["patience on step size"],
                        "PoR patience": fixed["patience on rejections"],
                        "RLF threshold": fixed["run-length filter"]},
           "families": {}, "examples": []}
    for name, group in F.FAMILIES.items():
        T = data.load(group, dim=256)
        H = [len(t["q"]) - 1 for t in T]
        st = {"LoopStop": [min(s, h) for s, h in zip(R.alg_stops(T), H)]}
        for k in ("PoU", "PoR", "RLF"):
            key, v = rules[k]
            st[k] = [min(s, h) for s, h in zip(R.stops_of(key, v, T), H)]
        every = np.array([applies_every_change(t["arm"]) for t in T])
        fam = {}
        for k, S in st.items():
            fam[k] = {"all": F.score(T, S)}
            for part, mask in (("every change applied", every), ("evaluator can reject", ~every)):
                idx = np.flatnonzero(mask)
                if len(idx):
                    fam[k][part] = F.score([T[i] for i in idx], [S[i] for i in idx])
        out["families"][name] = fam
        for fname, arm in EXAMPLES:
            if fname != name:
                continue
            # a scenario's mean curve with each rule's mean stop and mean delivered quality
            # (scenario means, since single loops are noisy)
            idx = [i for i, t in enumerate(T) if t["arm"] == arm]
            sub = [T[i] for i in idx]
            Hs = min(len(t["q"]) for t in sub)
            curve = np.mean([t["q"][:Hs] for t in sub], 0)
            se = np.std([t["q"][:Hs] for t in sub], 0, ddof=1) / np.sqrt(len(sub))
            out["examples"].append(dict(
                family=name, arm=arm, loops=len(sub), curve=[float(v) for v in curve],
                curve_se=[float(v) for v in se],
                peak_round=int(np.argmax(curve)) + 1, peak=float(curve.max()),
                rules={k: F.score(sub, [S[i] for i in idx]) for k, S in st.items()}))
        print(name, {k: (round(v["all"]["quality"], 3), round(v["all"]["rounds"], 1)) for k, v in fam.items()}, flush=True)
        del T
        gc.collect()
    names = list(out["families"])
    out["mean"] = {}
    for k in rules:
        out["mean"][k] = {"all": RB.mean_over([out["families"][n][k]["all"] for n in names])}
        for part in ("every change applied", "evaluator can reject"):
            have = [n for n in names if part in out["families"][n][k]]
            out["mean"][k][part] = RB.mean_over([out["families"][n][k][part] for n in have])
            out["mean"][k][part]["families"] = len(have)
    paths.save_json(out, os.path.join(R.OUT, "allocation.json"), indent=1)


if __name__ == "__main__":
    main()
