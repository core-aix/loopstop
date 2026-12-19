"""LLM roles and the held-out scorer for ARC-AGI-1.

The artifact is an output grid for the test input of a task. The generator
proposes a grid, the gate accepts or rejects a proposed grid, and the inspector
names one region that looks wrong for the fixer. Every role sees the training
pairs and the test input, which are what a solver of the benchmark sees. The
hidden test output is the quality and appears in no prompt, and
``assert_no_leak`` checks every prompt for it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from harness.models.ollama import OllamaError
from harness.paths import DATA as _DATA

SYSTEM = "Reply with JSON only."
Grid = List[List[int]]

DATA = _DATA / "ARC-AGI" / "data" / "evaluation"

SCENARIO = """You are solving a visual puzzle on a grid of colored cells, where each cell
holds a digit from 0 to 9 and each digit is a color. The puzzle shows a few
training examples, each an input grid and the output grid that the hidden rule
produces from it. The same rule turns the test input into the test output. Your
job is to work out the rule from the examples and produce the output grid for
the test input. Grids are written one row per line, the digits of a row
separated by spaces."""


def load_task(task_id: str) -> dict:
    return json.loads((DATA / f"{task_id}.json").read_text())


def task_ids() -> List[str]:
    return sorted(p.stem for p in DATA.glob("*.json"))


def render(grid: Grid) -> str:
    return "\n".join(" ".join(str(int(v)) for v in row) for row in grid)


def render_examples(task: dict) -> str:
    out = []
    for i, pair in enumerate(task["train"], 1):
        out.append(f"Example {i} input:\n{render(pair['input'])}\n"
                   f"Example {i} output:\n{render(pair['output'])}")
    return "\n\n".join(out)


class ArcOracle:
    """The held-out scorer. The harness alone calls it, after a grid is fixed.

    The quality is the share of cells that match the hidden answer, over the
    larger of the two areas, so a grid of the wrong size is charged for every
    cell it lacks or adds.
    """

    def __init__(self, task: dict, test_index: int = 0):
        self.answer: Grid = task["test"][test_index]["output"]
        self.calls = 0

    def score(self, grid: Optional[Grid]) -> float:
        self.calls += 1
        if not grid or not grid[0]:
            return 0.0
        a = self.answer
        ha, wa = len(a), len(a[0])
        hg, wg = len(grid), max(len(r) for r in grid)
        match = 0
        for i in range(min(ha, hg)):
            row = grid[i]
            for j in range(min(wa, len(row))):
                if int(row[j]) == int(a[i][j]):
                    match += 1
        return match / max(ha * wa, hg * wg)

    def leak_strings(self) -> List[str]:
        """The hidden answer rendered as a block and as JSON."""
        return [render(self.answer), json.dumps(self.answer)]


def assert_no_leak(text: str, oracle: ArcOracle, allowed: tuple = ()) -> None:
    """Refuse a prompt that carries the hidden answer.

    ``allowed`` holds the grids that the loop itself put in the prompt, namely
    the current grid and a proposal. A loop that has reached the answer holds
    it as its own state, which is not a leak, so those blocks are masked before
    the check.
    """
    masked = text
    for g in allowed:
        if g:
            masked = masked.replace(render(g), "<grid>")
    for bad in oracle.leak_strings():
        # a one-row answer can coincide with a legitimate row of another grid,
        # so only blocks of two rows or more are checked as a whole
        if "\n" in bad and bad in masked:
            raise AssertionError("prompt carries the hidden test output")
    if json.dumps(oracle.answer) in masked:
        raise AssertionError("prompt carries the hidden test output as JSON")


def parse_grid(obj: Any) -> Optional[Grid]:
    g = obj.get("grid") if isinstance(obj, dict) else None
    if not isinstance(g, list) or not g:
        return None
    out: Grid = []
    for row in g:
        if isinstance(row, str):
            row = [c for c in re.split(r"[\s,]+", row.strip()) if c != ""]
        if not isinstance(row, list) or not row:
            return None
        try:
            out.append([int(v) % 10 for v in row])
        except (TypeError, ValueError):
            return None
    w = len(out[0])
    if any(len(r) != w for r in out):
        return None
    if len(out) > 30 or w > 30:
        return None
    return out


@dataclass
class ArcGenerator:
    client: Any
    task: dict
    oracle: ArcOracle
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[Grid], instruction: Optional[str] = None) -> str:
        p = (f"{SCENARIO}\n\n{render_examples(self.task)}\n\n"
             f"Test input:\n{render(self.task['test'][0]['input'])}\n\n")
        if current is None:
            p += "Produce the output grid for the test input.\n"
        else:
            p += f"Your current output grid:\n{render(current)}\n\n"
            if instruction:
                p += (f"A reviewer has looked at this grid and says:\n  {instruction}\n\n"
                      "Carry that out. Produce the revised output grid.\n")
            else:
                p += "Produce one revised output grid.\n"
        p += ('Answer with exactly {"grid": [[<digits of row 1>], [<digits of row 2>], ...]}, '
              "every row a list of integers 0 to 9.")
        return p

    def initial(self) -> Optional[Grid]:
        return self.propose(None)

    def propose(self, current: Optional[Grid], instruction: Optional[str] = None) -> Grid:
        user = self.prompt(current, instruction)
        assert_no_leak(user, self.oracle, allowed=(current,))
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["grid"])
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        grid = parse_grid(obj)
        if grid is None:
            raise OllamaError(f"generator returned no usable grid: {str(obj)[:200]!r}")
        return grid


@dataclass
class ArcGate:
    client: Any
    task: dict
    oracle: ArcOracle
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Grid, proposal: Grid) -> str:
        return (f"{SCENARIO}\n\n{render_examples(self.task)}\n\n"
                f"Test input:\n{render(self.task['test'][0]['input'])}\n\n"
                f"Grid A, currently kept:\n{render(current)}\n\n"
                f"Grid B, proposed replacement:\n{render(proposal)}\n\n"
                "Replace A with B only if B is closer to the output that the rule "
                "of the examples produces from the test input.\n"
                'Answer with exactly {"accept": true} or {"accept": false}')

    def __call__(self, current: Grid, proposal: Grid, q_before: float) -> bool:
        user = self.prompt(current, proposal)
        assert_no_leak(user, self.oracle, allowed=(current, proposal))
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        v = obj["accept"]
        if isinstance(v, str):
            v = v.strip().lower() in ("true", "yes", "accept")
        return bool(v)


@dataclass
class ArcInspector:
    """Names one region of the current grid that looks wrong. Rejects nothing."""

    client: Any
    task: dict
    oracle: ArcOracle
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Grid) -> str:
        return (f"{SCENARIO}\n\n{render_examples(self.task)}\n\n"
                f"Test input:\n{render(self.task['test'][0]['input'])}\n\n"
                f"Current output grid:\n{render(current)}\n\n"
                "You inspect this grid for the solver who will change it. Name the "
                "one region that looks most wrong, by its rows and columns counted "
                "from 1, and say in one short sentence what is wrong there. Do not "
                "give the corrected cells.\n"
                'Answer with exactly {"rows": "<r1>-<r2>", "cols": "<c1>-<c2>", '
                '"problem": "<one sentence>"}')

    def inspect(self, current: Grid) -> Optional[str]:
        user = self.prompt(current)
        assert_no_leak(user, self.oracle, allowed=(current,))
        obj, reply = self.client.chat_json(
            SYSTEM, user, required_keys=["rows", "cols", "problem"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        problem = str(obj.get("problem") or "").strip()
        if not problem:
            return None
        return (f"Rows {obj.get('rows')}, columns {obj.get('cols')}: {problem}")
