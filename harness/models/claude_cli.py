#!/usr/bin/env python3
"""Claude models through the CLI, one call per role turn.

The CLI is an agent, not a bare model, so three things are pinned on every call
and none of them is optional:

* ``--tools ''`` — with tools enabled the generator could run the task's tests,
  and the tests are the held-out oracle. That would not look like a failure; it
  would look like a very good generator. Nothing else in the harness can catch
  it, so it is switched off at the call.
* a working directory with no ``CLAUDE.md`` — otherwise repository instructions
  join the prompt and the role stops being the role we wrote.
* ``--system-prompt`` rather than ``--append-system-prompt``, so the role's
  instructions replace the assistant persona instead of sitting under it.

``--effort`` is the thinking budget. The CLI reports cost per call, which is
accumulated here so a folder can be capped rather than estimated.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


class ClaudeError(RuntimeError):
    pass


class EmptyReply(ClaudeError):
    pass


class BudgetExhausted(ClaudeError):
    pass


_FENCE = re.compile(r"```(?:json)?\s*(.+?)```", re.S)


def extract_json(text: str) -> Any:
    """First JSON object in a reply, fenced or bare."""
    if not text:
        raise EmptyReply("empty reply")
    m = _FENCE.search(text)
    if m:
        try:
            return json.loads(m.group(1).strip())
        except json.JSONDecodeError:
            pass
    depth = start = 0
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    continue
    raise ClaudeError(f"no JSON in reply: {text[:200]!r}")


def extract_code(text: str) -> str:
    """The last fenced code block, or the whole reply if there is no fence."""
    blocks = re.findall(r"```(?:python)?\s*(.+?)```", text or "", re.S)
    if blocks:
        return blocks[-1].strip()
    return (text or "").strip()


@dataclass
class Budget:
    """Shared spend meter. Every client checks it before spending."""
    cap_usd: Optional[float] = None
    spent_usd: float = 0.0
    calls: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check(self) -> None:
        if self.cap_usd is not None and self.spent_usd >= self.cap_usd:
            raise BudgetExhausted(
                f"spent ${self.spent_usd:.2f} of ${self.cap_usd:.2f} cap")

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += float(usd or 0.0)
            self.calls += 1


#: The CLI's aliases follow the newest model of a tier, so "haiku" can resolve to a newer model
#: than Claude Haiku 4.5, which every role of the MLAgentBench-Kaggle family uses. Every
#: alias is therefore pinned to the full id the paper names, and a call whose reported model
#: differs from the pinned id raises ModelDrift, which the runners treat as a stop.
PINNED = {"haiku": "claude-haiku-4-5-20251001"}


class ModelDrift(RuntimeError):
    """The CLI answered with a model other than the one pinned."""


@dataclass
class ClaudeClient:
    model: str                      # "haiku" | "sonnet" | a full model id
    effort: str = "low"
    timeout: float = 300.0
    retries: int = 2
    budget: Optional[Budget] = None
    workdir: Optional[str] = None   # a directory with no CLAUDE.md
    #: filled per call, for the record
    last: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.model = PINNED.get(self.model, self.model)
        if self.workdir is None:
            self.workdir = tempfile.mkdtemp(prefix="claude-role-")
        os.makedirs(self.workdir, exist_ok=True)

    def chat(self, system: str, user: str) -> str:
        if self.budget:
            self.budget.check()
        cmd = ["claude", "-p", "--model", self.model, "--effort", self.effort,
               "--tools", "", "--system-prompt", system,
               "--output-format", "json", user]
        err = None
        for attempt in range(self.retries + 1):
            try:
                p = subprocess.run(cmd, capture_output=True, text=True,
                                   timeout=self.timeout, cwd=self.workdir)
            except subprocess.TimeoutExpired:
                err = f"timeout after {self.timeout}s"
                continue
            try:
                d = json.loads(p.stdout)
            except json.JSONDecodeError:
                err = f"unparseable CLI output: {(p.stdout or p.stderr)[:200]}"
                continue
            if self.budget:
                self.budget.add(d.get("total_cost_usd") or 0.0)
            if d.get("is_error"):
                err = f"CLI error: {str(d.get('result'))[:200]}"
                continue
            used = list((d.get("modelUsage") or {}).keys())
            if used and self.model.startswith("claude-") and not any(u.startswith(self.model) for u in used):
                raise ModelDrift(f"model drift: asked for {self.model}, the CLI answered with {used}")
            text = d.get("result") or ""
            self.last = {
                "cost_usd": d.get("total_cost_usd"),
                "duration_ms": d.get("duration_ms"),
                "num_turns": d.get("num_turns"),
                "thinking_tokens": (d.get("usage", {})
                                    .get("output_tokens_details", {})
                                    .get("thinking_tokens")),
                "model": list((d.get("modelUsage") or {}).keys()),
                "session_id": d.get("session_id"),
            }
            if not text.strip():
                err = "empty reply"
                continue
            return text
        raise ClaudeError(f"{self.model}: {err} after {self.retries + 1} attempts")

    def chat_json(self, system: str, user: str, required_keys=()) -> Any:
        text = self.chat(system, user)
        obj = extract_json(text)
        for k in required_keys:
            if k not in obj:
                raise ClaudeError(f"reply missing {k!r}: {str(obj)[:200]}")
        return obj


class RoleClient:
    """``ClaudeClient`` under the contract the loop roles expect from the local
    clients: ``chat`` returns a reply object with ``content`` and the usage
    fields, and ``chat_json`` returns the parsed object together with that
    reply. The CLI's cost per call is kept on the reply as ``cost_usd`` and
    summed in the shared budget, which stops the run at its cap."""

    def __init__(self, model: str, effort: str = "low", budget: Optional[Budget] = None,
                 timeout: float = 300.0, workdir: Optional[str] = None):
        self.model = model
        self.inner = ClaudeClient(model=model, effort=effort, timeout=timeout, budget=budget,
                                  workdir=workdir)
        self.retries = 2

    def _reply(self, text: str):
        from harness.models.ollama import OllamaReply
        last = self.inner.last or {}
        r = OllamaReply(content=text, thinking="", prompt_eval_count=0, eval_count=0,
                        done_reason="stop", wall_s=(last.get("duration_ms") or 0) / 1000.0)
        r.cost_usd = last.get("cost_usd")
        r.model_id = ",".join(last.get("model") or [])
        return r

    def chat(self, system: str, user: str):
        return self._reply(self.inner.chat(system, user))

    def chat_json(self, system: str, user: str, required_keys=()):
        last_text = ""
        for attempt in range(self.retries + 1):
            text = self.inner.chat(system, user)
            last_text = text
            try:
                obj = extract_json(text)
            except ClaudeError:
                obj = None
            if isinstance(obj, dict) and all(k in obj for k in required_keys):
                reply = self._reply(text)
                reply.parse_retries = attempt
                return obj, reply
            user = (user + "\n\nYour previous answer was not the required JSON object. "
                    "Reply with the JSON object alone and nothing else.")
        raise ClaudeError(f"{self.model} gave no parseable JSON in {self.retries + 1} attempts. "
                          f"Last answer began {last_text[:200]!r}")
