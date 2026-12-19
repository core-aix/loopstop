"""The roles of an MLAgentBench loop. The generator edits the modeling script,
the evaluator judges a proposed script against the kept one from the two
scripts and what they printed, the inspector names one problem, and the
validation check keeps a proposal only when its printed validation score is
better. No role sees the hidden rows or their score."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, List, Optional

SYSTEM_CODE = "You are a Python programmer. Reply with code only, in one ```python block."
SYSTEM_JSON = "Reply with JSON only."
#: The most characters of a script that a prompt shows. This was once 9,000,
#: below the length the scripts grow to within a few revisions (a mean of 12,000 under no
#: evaluator), so the generator rewrote a script it saw only in part and broke it. Now a
#: script is shown whole up to a limit that only an outsized script reaches, under a
#: 32k context.
LIMIT = 30000


class TruncatedReply(ValueError):
    """The model's reply hit the output limit inside its code block."""


def _text(reply) -> str:
    return reply if isinstance(reply, str) else getattr(reply, "content", str(reply))


def extract_code(text: str) -> Optional[str]:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len).strip()
    if "```" in text:
        # a code block that opened and never closed is a reply cut off at the output
        # limit; taking its text as the script used to hand the loop a file that
        # ends mid-statement
        raise TruncatedReply("the reply's code block never closed")
    t = text.strip()
    return t if ("import " in t and "read_csv" in t) else None


def _fmt(src: str) -> str:
    src = (src or "").strip()
    return src if len(src) <= LIMIT else src[:LIMIT] + "\n# ... truncated"


def format_report(report: Optional[dict], task: dict) -> str:
    """What the script printed, as the person running it would see it."""
    if not report:
        return ""
    out = []
    if report.get("error"):
        out.append(f"The script did not run to completion: {report['error']}")
    if report.get("val") is not None:
        out.append(f"{task['val_line']}: {report['val']:,.4f}".rstrip("0").rstrip("."))
    tail = (report.get("stdout") or "").strip().splitlines()[-6:]
    if tail:
        out.append("Last lines printed:\n  " + "\n  ".join(l[:160] for l in tail))
    return "\n".join(out) + "\n"


def brief(task: dict) -> str:
    return (f"Task: {task['summary']}\n\nThe benchmark's instructions: {task['problem']}\n\n"
            f"Data description:\n{task['description']}\n\n"
            + task.get("env_note",
                       f"The script runs in a folder that holds train.csv and test.csv. It must print the "
                       f"line '{task['val_line']}: <number>' for its validation split of train.csv and "
                       f"write submission.csv for every row of test.csv. Only the standard library, numpy, "
                       f"pandas and scikit-learn are installed.") + "\n")


@dataclass
class ScriptGenerator:
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: Optional[str], report: Optional[dict] = None,
               instruction: Optional[str] = None) -> str:
        p = brief(self.task)
        if current is None:
            p += ("\nStarter script, with the model section left to fill:\n```python\n"
                  + _fmt(self.task["starter"]) + "\n```\n\nFill in the script so that it trains a "
                  "model and prints the validation score.\n")
        else:
            p += "\nCurrent script:\n```python\n" + _fmt(current) + "\n```\n"
            p += "\nWhat it printed when run:\n" + format_report(report, self.task)
            if instruction:
                p += f"\nA reviewer says: {instruction}\n\nApply that and return the complete revised script.\n"
            else:
                p += ("\nImprove the script so that its validation score gets better, by changing "
                      "the model, its settings, or the features. Return the complete revised script.\n")
        return p + "Return the entire script."

    def propose(self, current: Optional[str], report: Optional[dict] = None,
                instruction: Optional[str] = None) -> str:
        user = self.prompt(current, report, instruction)
        raw = self.client.chat(SYSTEM_CODE, user)
        text = _text(raw)
        code = extract_code(text)
        if not code or "read_csv" not in code:
            raise ValueError(f"no script in reply: {text[:200]!r}")
        if self.log is not None:
            self.log.append({"role": "generator", "system": SYSTEM_CODE, "user": user,
                             "reply": raw, "client": self.client})
        return code


@dataclass
class ScriptGate:
    """Accepts or rejects a proposed script from the two scripts and what they printed."""
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str, cur_report: dict, proposal: str, prop_report: dict) -> str:
        return (brief(self.task)
                + "\nScript A, currently kept:\n```python\n" + _fmt(current) + "\n```\nWhat A printed:\n"
                + format_report(cur_report, self.task)
                + "\nScript B, proposed replacement:\n```python\n" + _fmt(proposal) + "\n```\nWhat B printed:\n"
                + format_report(prop_report, self.task)
                + "\nReplace A with B only if B is more likely to predict the unseen rows of test.csv "
                  "better.\nAnswer with exactly {\"accept\": true} or {\"accept\": false}")

    def __call__(self, current, cur_report, proposal, prop_report) -> bool:
        user = self.prompt(current, cur_report, proposal, prop_report)
        obj, reply = self.client.chat_json(SYSTEM_JSON, user, required_keys=["accept"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM_JSON, "user": user,
                             "reply": reply, "client": self.client})
        return bool(obj.get("accept"))


@dataclass
class ScriptInspector:
    """Names the one problem it finds in the script, or says there is none."""
    client: Any
    task: dict
    log: Optional[List[dict]] = field(default=None, repr=False)

    def prompt(self, current: str, report: dict) -> str:
        return (brief(self.task)
                + "\nScript under review:\n```python\n" + _fmt(current) + "\n```\nWhat it printed:\n"
                + format_report(report, self.task)
                + "\nCheck this script. If nothing should change, say so. Otherwise name the one "
                  "change most likely to make it predict the unseen rows better, in one sentence, "
                  "without giving code.\n"
                  "Answer with exactly {\"correct\": true} or {\"correct\": false, \"problem\": \"<one sentence>\"}")

    def inspect(self, current: str, report: dict) -> Optional[str]:
        user = self.prompt(current, report)
        obj, reply = self.client.chat_json(SYSTEM_JSON, user, required_keys=["correct"])
        if self.log is not None:
            self.log.append({"role": "evaluator", "system": SYSTEM_JSON, "user": user,
                             "reply": reply, "client": self.client})
        if bool(obj.get("correct")):
            return None
        return str(obj.get("problem") or "").strip() or "the script should be improved"


def validation_gate(task: dict, cur_report: dict, prop_report: dict) -> bool:
    """The benchmark's own check, as an evaluator: keep the proposal only if it ran
    and its printed validation score is better than the kept script's."""
    if not prop_report.get("ok") or prop_report.get("val") is None:
        return False
    if not cur_report.get("ok") or cur_report.get("val") is None:
        return True
    if task["metric"] in ("accuracy", "mapk", "dice"):   # higher is better
        return prop_report["val"] > cur_report["val"]
    return prop_report["val"] < cur_report["val"]
