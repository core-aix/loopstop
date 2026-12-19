"""Sentence embeddings of every artifact of a family, for the embedding comparison of
the paper (LoopStop on the sketch against LoopStop on the embedding).

For every loop of every scenario the artifact of each round is rendered as
text, a source file as itself, a worked solution with its answer (--field math), a
TravelPlanner plan as analysis/data.py renders it for the sketch (--field plan), a grid as its
rows of digits and a controller's parameter vector (--field k_after) as its entries
rendered as text, and embedded
with a sentence-transformer. The output is one .npz per scenario holding, for
each (task, seed), the array of embeddings by round. A round that changed
nothing repeats the previous artifact and so the previous embedding.

    python harness/tools/embed_artifacts.py <folder dir> <out dir> [--model PATH] [--field FIELD] [--device cpu]
"""
import argparse, glob, json, os, sys
import numpy as np


def rows_of(path):
    # the rows of a scenario: a plain rounds.jsonl, or its parts under either naming
    # (rounds.jsonl.part*.jsonl as a run leaves them, rounds.part*.jsonl after harness/tools/split_rows.py)
    files = (sorted(glob.glob(path + ".part*.jsonl"))
             or sorted(glob.glob(path.replace(".jsonl", ".part*.jsonl")))
             or [path])
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        pass


def plan_text(plan):
    """A TravelPlanner plan, a list of day dicts, as text: one ``field: value`` per entry,
    day by day, as analysis/data.py renders it for the sketch."""
    if not plan:
        return ""
    if isinstance(plan, str):
        return plan
    out = []
    for day in plan:
        if isinstance(day, dict):
            out.extend(f"{k}: {v}" for k, v in day.items())
        else:
            out.append(str(day))
        out.append("")
    return "\n".join(out)


def clean(text):
    """A string the tokenizer accepts: a lone surrogate (one TravelPlanner row holds one)
    makes the Rust tokenizer raise, so it is replaced."""
    return str(text).encode("utf-8", "replace").decode("utf-8")


def as_text(v, field):
    """A grid as its rows of digits, a numeric vector as its entries, text as itself."""
    if field == "plan":
        return clean(plan_text(v))
    if field == "grid":
        return "\n".join(" ".join(str(c) for c in row) for row in v)
    if field == "k_after":
        return " ".join(f"{float(c):.6g}" for c in np.ravel(np.asarray(v, float)))
    return clean(v) if isinstance(v, str) else v


def loops_of(path, field):
    groups = {}
    for r in rows_of(path):
        # a family without tasks (the controllers) has one loop per seed, keyed as seed|seed
        groups.setdefault((r.get("task_id", r["seed"]), r["seed"]), {})[r["round"]] = r
    for key, by_round in sorted(groups.items()):
        held, texts = "", []
        if field == "math":
            # the worked solution carried over rows whose solution is empty, followed by
            # the answer of the row, as data._math_texts gives the sketch (GPQA Diamond)
            for t in sorted(by_round):
                r = by_round[t]
                if r.get("solution"):
                    held = r["solution"]
                # clean: a lone surrogate in a stored solution (one SciBench loop holds one)
                # makes the tokenizer raise
                texts.append(clean(f"{held}\n\nanswer: {r['answer']}" if r.get("answer") is not None else held))
            yield key, texts
            continue
        for t in sorted(by_round):
            v = by_round[t].get(field)
            if field == "plan":
                v = plan_text(v)
            if v is not None and (field == "k_after" or v):
                held = as_text(v, field)
            texts.append(held)
        yield key, texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("out")
    ap.add_argument("--model", default=os.environ.get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    ap.add_argument("--field", default=None, help="code, grid, math (solution and answer), plan (TravelPlanner), or k_after for a numeric artifact")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(a.model, device=a.device)
    os.makedirs(a.out, exist_ok=True)
    field = a.field or ("grid" if "arc" in a.folder else "code")
    for cond in sorted(os.listdir(a.folder)):
        path = os.path.join(a.folder, cond, "rounds.jsonl")
        if not (os.path.isfile(path) or glob.glob(path + ".part*.jsonl")
                or glob.glob(path.replace(".jsonl", ".part*.jsonl"))):
            continue
        loops = list(loops_of(path, field))
        uniq = sorted({t for _, ts in loops for t in ts})
        emb = model.encode(uniq, batch_size=256, convert_to_numpy=True,
                           normalize_embeddings=True, show_progress_bar=False)
        index = {t: i for i, t in enumerate(uniq)}
        out = {f"{k[0]}|{k[1]}": emb[[index[t] for t in ts]] for k, ts in loops}
        dst = os.path.join(a.out, cond + ".npz")
        np.savez_compressed(dst, **out)
        print(f"wrote {os.path.abspath(dst)}: {len(loops)} loops, {len(uniq)} distinct artifacts",
              flush=True)


if __name__ == "__main__":
    main()
