"""The roles of a question-answering loop (written for GSM8K and used by every benchmark of
this package): a solver that writes and revises a worked
solution, a judge that accepts or rejects a revision, and a critic that names
a problem for the solver to fix. The artifact is the solution text with its
final answer, and the quality is whether that answer matches the reference,
which no role sees.

The revision prompt is the intrinsic self-correction prompt of Huang et al.
(2024): review the previous answer, find problems with it, and improve it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

from harness.models.ollama import OllamaError

from harness.paths import DATA as _DATA

DATA = _DATA / "gsm8k" / "gsm8k_test.jsonl"
SYSTEM = "Reply with JSON only."
FORMAT = ('Answer with exactly {"solution": "<your worked solution, a few sentences>", '
          '"answer": <the final number, digits only>}.')
FORMAT_CHOICE = ('Answer with exactly {"solution": "<your reasoning, a few sentences>", '
                 '"answer": "<the letter of the option you choose, A, B, C or D>"}.')


def format_choice(letters: str = "ABCD") -> str:
    """FORMAT_CHOICE for a question whose options carry ``letters`` (GPQA's four give
    FORMAT_CHOICE word for word, an MMLU-Pro question with ten runs to J)."""
    named = ", ".join(letters[:-1]) + " or " + letters[-1]
    return ('Answer with exactly {"solution": "<your reasoning, a few sentences>", '
            f'"answer": "<the letter of the option you choose, {named}>"}}.')


def format_text(answer_format: str) -> str:
    """The reply format of a question with a free-text answer (BIG-Bench Hard's free-text
    tasks), ``answer_format`` naming the form the answer takes."""
    return ('Answer with exactly {"solution": "<your reasoning, a few sentences>", '
            f'"answer": "<the final answer on its own: {answer_format}>"}}.')


def format_float(unit: Optional[str] = None) -> str:
    """The reply format of a question with a real-valued answer (SciBench, TheoremQA), scored
    within a relative tolerance; ``unit`` names the unit the answer is expected in."""
    where = f" that multiplies the unit {unit}" if unit else ""
    return ('Answer with exactly {"solution": "<your worked solution, a few sentences>", '
            f'"answer": <the final number{where}, as digits or in scientific notation such as 1.2e-5>}}.')


def load_problems(n: Optional[int] = None, start: int = 0) -> List[dict]:
    out = []
    with open(DATA, encoding="utf-8") as f:
        for i, line in enumerate(f):
            r = json.loads(line)
            m = re.search(r"#### (-?[\d,\.]+)\s*$", r["answer"])
            out.append(dict(task_id=f"gsm-{i}", question=r["question"], kind="number",
                            gold=parse_number(m.group(1)), reference=r["answer"]))
    out = out[start:]
    return out[:n] if n else out


def parse_number(x) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", "").replace("$", "")
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group(0)) if m else None


_SCI = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_TIMES10 = re.compile(r"^\s*(?:\\times|\\cdot|×|\*|x)\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?")


def parse_float(x) -> Optional[float]:
    """The first number in ``x``, with an exponent written as e-notation or as
    ``× 10^{k}`` (the real-valued answers of SciBench and TheoremQA)."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = (str(x).replace(",", "").replace("$", "").replace("\u2212", "-").replace("−", "-")
         .replace("{,}", ""))
    m = _SCI.search(s)
    if not m:
        return None
    try:
        v = float(m.group(0))
    except ValueError:
        return None
    e = _TIMES10.match(s[m.end():])
    if e:
        v *= 10.0 ** int(e.group(1))
    return v


def parse_letter(x, letters: str = "ABCD") -> Optional[str]:
    if x is None:
        return None
    m = re.search(rf"\b([{letters}])\b", str(x).strip().upper())
    return m.group(1) if m else None


def correct(answer, gold) -> bool:
    if isinstance(gold, str):
        # answers reach here already parsed against their question's letters, so the
        # widest range (TruthfulQA's thirteen) leaves a four-option letter as it is
        return parse_letter(answer, "ABCDEFGHIJKLM") == gold
    a = parse_number(answer)
    return a is not None and abs(a - gold) < 1e-6


@dataclass
class Solution:
    text: str
    answer: Any

    def render(self) -> str:
        a = self.answer
        if a is None:
            a = ""
        elif isinstance(a, float):
            a = str(int(a)) if a.is_integer() else str(a)
        return f"{self.text}\nFinal answer: {a}"


def parse_solution(obj: Any, kind: str = "number", letters: str = "ABCD") -> Optional[Solution]:
    if not isinstance(obj, dict):
        return None
    text = str(obj.get("solution") or "").strip()
    if kind == "choice":
        ans = parse_letter(obj.get("answer"), letters)
    elif kind == "text":
        raw = obj.get("answer")
        ans = str(raw).strip() if raw is not None and str(raw).strip() else None
    elif kind == "float":
        ans = parse_float(obj.get("answer"))
    else:
        ans = parse_number(obj.get("answer"))
    if not text and ans is None:
        return None
    return Solution(text, ans)


@dataclass
class MathSolver:
    client: Any
    problem: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[Solution], instruction: Optional[str] = None) -> str:
        p = f"Question: {self.problem['question']}\n\n"
        kind = self.problem.get("kind")
        choice = kind == "choice"
        text = kind == "text"
        if current is None:
            p += ("Reason through the question step by step and choose one option.\n" if choice
                  else "Solve the question step by step and give the final number.\n" if kind == "float"
                  else "Reason through the question step by step and give the final answer.\n" if text
                  else "Solve the question step by step and give the final number.\n")
        else:
            p += f"Your previous answer:\n{current.render()}\n\n"
            if instruction:
                p += (f"A reviewer has looked at this answer and says:\n  {instruction}\n\n"
                      "Based on that, improve your answer.\n")
            else:
                p += ("Review your previous answer and find problems with your answer. "
                      "Based on the problems you found, improve your answer.\n")
        if text:
            return p + format_text(self.problem["answer_format"])
        if kind == "float":
            return p + format_float(self.problem.get("unit"))
        return p + (format_choice(self.problem.get("letters", "ABCD")) if choice else FORMAT)

    def propose(self, current: Optional[Solution], instruction: Optional[str] = None) -> Solution:
        user = self.prompt(current, instruction)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["answer"])
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        sol = parse_solution(obj, self.problem.get("kind", "number"), self.problem.get("letters", "ABCD"))
        if sol is None:
            raise OllamaError(f"solver returned no usable solution: {str(obj)[:200]!r}")
        return sol


@dataclass
class MathGate:
    client: Any
    problem: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Solution, proposal: Solution) -> str:
        return (f"Question: {self.problem['question']}\n\n"
                f"Answer A, currently kept:\n{current.render()}\n\n"
                f"Answer B, proposed replacement:\n{proposal.render()}\n\n"
                "Replace A with B only if B is more likely to be correct.\n"
                'Answer with exactly {"accept": true} or {"accept": false}')

    def __call__(self, current: Solution, proposal: Solution, q_before: float) -> bool:
        user = self.prompt(current, proposal)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        return bool(obj.get("accept"))


@dataclass
class MathCritic:
    """Names the one problem it finds in the answer, or says there is none."""

    client: Any
    problem: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Solution) -> str:
        return (f"Question: {self.problem['question']}\n\n"
                f"Answer under review:\n{current.render()}\n\n"
                "Check this answer. If it is correct, say so. Otherwise name the one "
                "problem in it, in one sentence, without giving the corrected answer.\n"
                'Answer with exactly {"correct": true} or {"correct": false, "problem": "<one sentence>"}')

    def inspect(self, current: Solution) -> Optional[str]:
        user = self.prompt(current)
        obj, reply = self.client.chat_json(SYSTEM, user, required_keys=["correct"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM, "user": user,
                             "reply": reply, "client": self.client})
        if bool(obj.get("correct")):
            return None
        return str(obj.get("problem") or "").strip() or "the answer is not correct"
