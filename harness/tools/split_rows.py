"""Split a scenario's rows file into parts that a repository will take.

A rows file that grows past a hosting limit of 100 MB is stored as
``rounds.partNNN.jsonl`` beside an empty or absent ``rounds.jsonl``, which is
what ``data.parts_of`` reads (the parts in order, then the plain file). A
rsync from the cluster brings the whole ``rounds.jsonl`` back beside the old
parts, so the rows are then held twice and the plain file is too large to
push. This script rebuilds the parts from every row on disk, deduplicated by
loop and round with the last row kept, and removes the plain file.

    python harness/tools/split_rows.py results/loops/arc-agi/*/
"""
import glob, json, os, sys

PART = 32 * 1024 * 1024   # bytes per part, under the limit with room to spare


def rows_of(folder):
    base = os.path.join(folder, "rounds")
    files = sorted(glob.glob(base + ".part*.jsonl"))
    if os.path.exists(base + ".jsonl"):
        files.append(base + ".jsonl")
    keep = {}
    n = 0
    for f in files:
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n += 1
                keep[(r.get("task_id"), r.get("seed"), r["round"])] = line
    return files, n, [keep[k] for k in sorted(keep, key=lambda k: (str(k[0]), k[1], k[2]))]


def main(folders):
    for folder in folders:
        folder = folder.rstrip("/")
        files, n, lines = rows_of(folder)
        for f in files:
            os.remove(f)
        i, size, out = 0, PART, None
        for line in lines:
            if size + len(line) + 1 > PART:
                if out:
                    out.close()
                i += 1
                out = open(os.path.join(folder, f"rounds.part{i:03d}.jsonl"), "w")
                size = 0
            out.write(line + "\n")
            size += len(line) + 1
        if out:
            out.close()
        print(f"wrote {i} parts under {os.path.abspath(folder)}: {n} rows on disk, "
              f"{len(lines)} distinct")


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0 if sys.argv[1:] else 2)
    main(sys.argv[1:])
