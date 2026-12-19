"""The loop traced in Appendix C of the paper. One short agent loop, three views
(the artifact, the transcript and the proposal) and the sketches the statistic
reads. Every number the paper quotes for the example is computed here, and the
keys "code", "conversation" and "proposal" are the names under which
results/analysis/numbers.json records the artifact, the transcript and the proposal view."""
import collections
import numpy as np

from . import detect, sketch

# ---- the loop. Two files in the repository, three rounds, the third rejected.
FILE_A = "parse.py"
FILE_B = "util.py"
_B = "def clean(x):\n    return x\n"
CODE = [
    {FILE_A: "def parse(s):\n    return s.split(',')\n", FILE_B: _B},
    {FILE_A: "def parse(s):\n    if not s:\n        return []\n"
             "    return s.split(',')\n", FILE_B: _B},
    {FILE_A: "def parse(s):\n    if s is None:\n        return []\n"
             "    return s.strip().split(',')\n", FILE_B: _B},
    {FILE_A: "def parse(s):\n    if s is None:\n        return []\n"
             "    return s.strip().split(',')\n", FILE_B: _B},   # round 3 was rejected
]
TURNS = [
    "user: the parser crashes on empty input",
    "assistant: I will add a guard for the empty case",
    "assistant: a None check is safer, and it should drop whitespace",
    "assistant: rename parse to split_fields for clarity",
]
PROPOSED = [CODE[1], CODE[2], CODE[3],
            {FILE_A: "def split_fields(s):\n    if s is None:\n        return []\n"
                     "    return s.strip().split(',')\n", FILE_B: _B}]
APPLIED = np.array([1.0, 1.0, 1.0, 0.0])


def code_parts(files):
    """The structured rule. A repository is a tree, so a part is a root-to-leaf
    path, and a token of a file is one further step of that file's path."""
    out = collections.Counter()
    for path in sorted(files):
        for tok, _ in sketch.text_parts(files[path]):
            out[f"/{path}/{tok}"] += 1
    return out


def talk_parts(turns_so_far):
    """The text rule on the transcript, which is appended to and never revised."""
    return collections.Counter(k for k, _ in sketch.text_parts("\n".join(turns_so_far)))


def trace(dim=64):
    views = {
        "code": [code_parts(f) for f in CODE],
        "conversation": [talk_parts(TURNS[:i + 1]) for i in range(len(TURNS))],
        "proposal": [code_parts(f) for f in PROPOSED],
    }
    out = {}
    for name, parts in views.items():
        x = np.array([sketch.sketch(list(p.items()), dim=dim) for p in parts])
        added = [sorted(k for k in set(a) | set(b) if b.get(k, 0) > a.get(k, 0))
                 for a, b in zip(parts[:-1], parts[1:])]
        removed = [sorted(k for k in set(a) | set(b) if b.get(k, 0) < a.get(k, 0))
                   for a, b in zip(parts[:-1], parts[1:])]
        out[name] = dict(parts=parts, x=x, added=added, removed=removed,
                         grows=detect.accumulating([dict(p) for p in parts]),
                         moves_regardless=detect.unconditional(x, APPLIED, n_min=1))
    return out


if __name__ == "__main__":
    tr = trace()
    print("round 1 of the loop")
    print("  transcript  :", TURNS[0][:60])
    print("  code change :", "a guard for the empty case in parse.py\n")
    for name, d in tr.items():
        print(f"{name}")
        print(f"   parts at round 0 {len(d['parts'][0]):4d}   at round 3 {len(d['parts'][-1]):4d}")
        for t in range(3):
            print(f"   round {t+1}: added {len(d['added'][t]):3d} parts, removed {len(d['removed'][t]):3d}, "
                  f"update magnitude {np.linalg.norm(d['x'][t+1]-d['x'][t]):6.3f}")
        print(f"   only ever grows: {d['grows']}   changes whatever the loop decides: {d['moves_regardless']}")
        print()
    print("parts of the artifact view that round 1 added and removed")
    print("   added  ", tr["code"]["added"][0])
    print("   removed", tr["code"]["removed"][0])
    print("   util.py contributes", sum(1 for k in tr["code"]["parts"][0] if k.startswith("/util.py")),
          "parts and none of them appear in any update")
