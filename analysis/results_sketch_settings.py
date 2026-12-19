"""The settings of the sketch, swept once for Appendix "The settings of the sketch":
the dimension, the part size and the update's normalization on BigCodeBench-Hard, and the
dimension and the scale of the numeric coordinates on cruise control, each with LoopStop at its
fixed settings. Every point loads the family afresh at that setting through the loader's
cache, so this is not part of the chain, which computes each sketch once. The dimensions stop at 1024, since a path of 3,360 loops at 4,096 coordinates
would take several gigabytes. Output: results/analysis/sketch_settings.json.

    python results_sketch_settings.py <point>   # one point, to results/analysis/sketch_settings/<point>.json
    python results_sketch_settings.py --merge   # every point file into results/analysis/sketch_settings.json
    python results_sketch_settings.py --list    # the point names
"""
import glob, json, os, sys, time
import data, paths, results as R

OUT = os.path.join(paths.ANALYSIS, "sketch_settings.json")
PARTS = os.path.join(paths.ANALYSIS, "sketch_settings")

#: the BigCodeBench-Hard loops of the sweep: seeds 0 to 4 of the first folder, 3,360 loops
CODE_SWEEP = [g for g in data.CODE_PILOT if g[0] == data.CODE_FOLDERS[0]]

POINTS = {}
for w in (16, 64, 256, 1024):
    POINTS[f"control width {w}"] = ("control", data.PRIMARY, dict(dim=w))
    POINTS[f"codehard width {w}"] = ("codehard", CODE_SWEEP, dict(dim=w))
POINTS["control unit scale"] = ("control", data.PRIMARY, dict(dim=256, unit_scale=True))
for n in (1, 2, 3):
    for norm in (True, False):
        POINTS[f"codehard parts of {n} tokens, {'normalized' if norm else 'not normalized'}"] = \
            ("codehard", CODE_SWEEP, dict(dim=256, n=n, normalize=norm))


def score(T):
    return dict(R.stop_score(T, [R.alg(t) for t in T]), n=len(T))


def main():
    if "--list" in sys.argv:
        print("\n".join(POINTS)); return
    if "--merge" in sys.argv:
        out = {"control": {}, "codehard": {}}
        for f in sorted(glob.glob(os.path.join(PARTS, "*.json"))):
            d = json.load(open(f)); out[d["family"]][d["point"]] = d["score"]
        paths.save_json(out, OUT, indent=1)
        print({k: len(v) for k, v in out.items()}, "points per family")
        return
    name = sys.argv[1]
    fam, group, kw = POINTS[name]
    t0 = time.time()
    sc = score(data.load(group, **kw))
    paths.save_json(dict(point=name.split(" ", 1)[1], family=fam, score=sc),
                    os.path.join(PARTS, name.replace(" ", "_").replace(",", "") + ".json"), indent=1)
    print(name, sc, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
