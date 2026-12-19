#!/usr/bin/env python3
"""The four roles for the coding loop. None of them ever sees a test.

The task statement is the one the benchmark gives a solver. The hidden tests are
the oracle and appear in no prompt; ``assert_no_leak`` checks every assembled
prompt before it is sent, because a single leak would turn a measurement of
judgement into a measurement of reading comprehension.

Roles:
  Generator   proposes a solution, optionally repairing one under an instruction
  Gate        accepts or rejects a proposed replacement
  Inspector   names one thing to change and rejects nothing
  Selector    ranks two candidates, which is the mechanism the verifier
              literature actually uses: sample many, keep the best
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

SYSTEM_CODE = "You are a Python programmer. Reply with code only, in one ```python block."
SYSTEM_JSON = "Reply with JSON only."

# Words that would only appear if the harness leaked its own scoring.
BANNED = [r"\bunittest\b", r"\bTestCase\b", r"\bassertEqual\b", r"\bhidden test",
          r"\btest_\w+\(", r"\bpassing tests\b", r"\bfraction of tests\b"]


def assert_no_leak(prompt: str) -> None:
    for pat in BANNED:
        if re.search(pat, prompt):
            raise AssertionError(f"prompt leaks the oracle: matched {pat!r}")


def _fmt_code(src: str, limit: int = 6000) -> str:
    src = (src or "").strip()
    if len(src) > limit:
        src = src[:limit] + "\n# ... truncated"
    return src


def format_report(report: Optional[dict]) -> str:
    """The public checks, as a developer would see them from a test run.

    This is evidence, not the quality: it covers a strict subset of the checks
    the artifact is graded on, which is the whole point. A change that satisfies
    what is visible while breaking what is not is exactly the harm the theory
    calls beta, and it can only be observed if the two sets differ."""
    if not report:
        return ""
    out = [f"\nResult of the checks you can see: {report['passed']} of "
           f"{report['total']} passed."]
    if report.get("error"):
        out.append(f"  The file did not run: {report['error']}")
    for name, msg in list(report.get("failures", {}).items())[:4]:
        out.append(f"  FAILED {name}: {msg}")
    return "\n".join(out) + "\n"


@dataclass
class CodeGenerator:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[str], instruction: Optional[str] = None,
               report: Optional[dict] = None) -> str:
        p = self.task["instruct_prompt"].strip() + "\n"
        if current is None:
            p += "\nWrite the complete solution.\n"
        else:
            p += ("\nCurrent solution:\n```python\n" + _fmt_code(current) + "\n```\n")
            p += format_report(report)
            if instruction:
                p += f"\nA reviewer says: {instruction}\n\nApply that and return the complete revised solution.\n"
            elif report:
                p += "\nRevise the solution to fix what failed.\n"
            else:
                p += "\nPropose one revised version of the complete solution.\n"
        p += "Return the entire file, including imports and the function definition."
        return p

    def propose(self, current: Optional[str], instruction: Optional[str] = None,
                report: Optional[dict] = None) -> str:
        from harness.models.claude_cli import extract_code
        user = self.prompt(current, instruction, report)
        assert_no_leak(user)
        text = self.client.chat(SYSTEM_CODE, user)
        code = extract_code(text)
        if not code or "def " not in code:
            raise ValueError(f"no function in reply: {text[:200]!r}")
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM_CODE, "user": user,
                             "reply": text, "meta": dict(self.client.last)})
        return code


@dataclass
class CodeGate:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str, proposal: str) -> str:
        return (self.task["instruct_prompt"].strip() + "\n"
                "\nVersion A (currently kept):\n```python\n" + _fmt_code(current) + "\n```\n"
                "\nVersion B (proposed replacement):\n```python\n" + _fmt_code(proposal) + "\n```\n"
                "\nReplace A with B only if B is a better solution to the task above.\n"
                'Answer with exactly {"accept": true} or {"accept": false}')

    def __call__(self, current: str, proposal: str, q_before: float) -> bool:
        user = self.prompt(current, proposal)
        assert_no_leak(user)
        obj = self.client.chat_json(SYSTEM_JSON, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "gate", "system": SYSTEM_JSON, "user": user,
                             "reply": str(obj), "meta": dict(self.client.last)})
        v = obj["accept"]
        if isinstance(v, str):
            v = v.strip().lower() in ("true", "yes", "accept")
        return bool(v)


@dataclass
class CodeInspector:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str) -> str:
        return (self.task["instruct_prompt"].strip() + "\n"
                "\nCurrent solution:\n```python\n" + _fmt_code(current) + "\n```\n"
                "\nName the single most important thing to change about this solution so it "
                "better solves the task. One sentence, no code.\n"
                'Answer with exactly {"change": "<one sentence>"}')

    def inspect(self, current: str) -> Optional[str]:
        user = self.prompt(current)
        assert_no_leak(user)
        obj = self.client.chat_json(SYSTEM_JSON, user, required_keys=["change"])
        if self.log is not None:
            self.log.append({"role": "inspector", "system": SYSTEM_JSON, "user": user,
                             "reply": str(obj), "meta": dict(self.client.last)})
        s = str(obj["change"]).strip()
        return s or None


@dataclass
class CodeSelector:
    """Ranks two candidates, as the verifier literature does: sample many, keep
    the best. Scores both on one scale so a tie is expressible rather than
    forced into a choice."""
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, a: str, b: str) -> str:
        return (self.task["instruct_prompt"].strip() + "\n"
                "\nCandidate A:\n```python\n" + _fmt_code(a) + "\n```\n"
                "\nCandidate B:\n```python\n" + _fmt_code(b) + "\n```\n"
                "\nRate how well each candidate solves the task, from 1 (does not solve it) "
                "to 20 (fully solves it).\n"
                'Answer with exactly {"score_a": <integer>, "score_b": <integer>}')

    def compare(self, a: str, b: str) -> tuple:
        user = self.prompt(a, b)
        assert_no_leak(user)
        obj = self.client.chat_json(SYSTEM_JSON, user,
                                    required_keys=["score_a", "score_b"])
        if self.log is not None:
            self.log.append({"role": "selector", "system": SYSTEM_JSON, "user": user,
                             "reply": str(obj), "meta": dict(self.client.last)})
        return float(obj["score_a"]), float(obj["score_b"])


@dataclass
class TestGate:
    """A gate that runs the checks it can see, and keeps the change only if more
    of them pass.

    It is deterministic and needs no model, which is the point: the theory says
    an evaluator raises the resting point when it admits gain and refuses harm,
    and this one does that on the visible checks by construction. What it cannot
    do is see the held-out ones, so it admits harm exactly when a change passes
    more visible checks while breaking hidden ones. That is beta with a concrete
    mechanism -- overfitting to what is measured -- rather than a modelling
    abstraction.
    """
    oracle: Any
    public_share: float = 0.4
    #: "strict" keeps a change only on MORE visible passes; "lenient" keeps it on
    #: no fewer. The threshold is the alpha/beta dial in its simplest form:
    #: strict refuses harm well and discards gains that leave the visible count
    #: untouched, and lenient keeps those gains at the cost of admitting neutral
    #: changes that quietly break held-out checks.
    threshold: str = "strict"
    log: Optional[List[dict]] = field(default=None, repr=False)
    #: The public score of the file the loop holds, keyed by its text. The held
    #: file changes only when a proposal is kept, so scoring it again on every
    #: round ran the visible tests a third time for nothing.
    _held: dict = field(default_factory=dict, repr=False)

    def __call__(self, current: str, proposal: str, q_before: float) -> bool:
        if current not in self._held:
            self._held.clear()
            self._held[current] = self.oracle.score_split(current, self.public_share)[1]
        rc = self._held[current]
        _, rp = self.oracle.score_split(proposal, self.public_share)
        keep = (rp["passed"] >= rc["passed"] if self.threshold == "lenient"
                else rp["passed"] > rc["passed"])
        if self.log is not None:
            self.log.append({"role": f"test-gate/{self.threshold}", "system": "",
                             "user": f"public {rc['passed']}/{rc['total']} -> "
                                     f"{rp['passed']}/{rp['total']}",
                             "reply": str(keep), "meta": {"cost_usd": 0.0}})
        return keep
