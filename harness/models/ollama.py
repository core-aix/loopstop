"""Ollama chat backend for the two local models.

Every measurement is a pile of model calls, and a
silent truncation or a mis-parsed thinking field corrupts ``alpha`` and ``beta``
with no error anywhere. This module makes those failures loud.

Three properties of the servers decide the design:

1. ``POST /v1/chat/completions`` accepts a ``num_ctx`` field, ignores it, and
   returns 200, so it cannot control the context window. Neither model's
   Modelfile sets ``num_ctx``, so the server applies its own small default and
   silently truncates a long prompt. We therefore use the native
   ``POST /api/chat``, which honours ``options``.

   **An oversized prompt is truncated silently and the reply looks perfect.**
   Measured on ``muse-glimmer:30b`` at ``num_ctx=32768``, a prompt of about
   61000 tokens came back with ``prompt_eval_count = 16387``, which is
   ``num_ctx/2``, ``done_reason = "stop"``, and the exactly correct answer. The
   same prompt at ``num_ctx`` of 2048 and 4096 reported 1027 and 2051, again
   half. The server therefore reports the token count of the **truncated**
   prompt, so a check of ``prompt_eval_count`` against ``num_ctx`` can never
   fire. Detection has to happen client side, by estimating the prompt's token
   count before sending and comparing the reported count against a lower bound
   afterwards. There is no tokenizer endpoint on this server, ``/api/tokenize``
   returns 404 and ``/api/embed`` is disabled, so the estimate is from the
   character count. Prompts that genuinely fit report their real size, measured
   at 3.1 to 3.8 characters per token for filler text.
2. Both models are reasoning models. The chain of thought comes back in
   ``message.thinking``, separate from ``message.content``. A one-line JSON reply
   consumed 112 to 347 output tokens, nearly all of it thinking.
3. Both default to ``temperature 1``. A measurement must not run on that by
   accident, so ``temperature`` is a required argument with no default.
4. **Thinking dominates the wall time, and it can be switched off.** The native
   endpoint takes a top-level ``think`` boolean. On the same 100-token evaluator
   prompt, measured:

   =================================== ======== ============ =================
   setting                             wall     output tok   answer
   =================================== ======== ============ =================
   ``nemotron`` default (thinking)      16.7 s   4096         **empty**, length
   ``nemotron`` ``think=False``          3.5 s      6         correct
   ``muse`` default (thinking)          48 to 72 s 2607-3798  correct
   ``muse`` ``think=False``             17.6 s   780          correct
   =================================== ======== ============ =================

   So ``nemotron`` with ``think=False`` is roughly fourteen times faster than
   ``muse`` and about twenty times faster than the thinking default, which is
   what makes a folder of thousands of rounds feasible.

   Note the second row. With thinking left on, ``nemotron`` spends the whole
   4096-token budget on thinking and returns **empty content** with
   ``done_reason="length"``, which this client treats as a failed call and
   retries at a doubled budget. Capping ``num_predict`` to curb thinking does not
   work either, since ``muse`` at ``num_predict=256`` also returns empty content.

   Thinking on against thinking off is itself an evaluator setting, the
   "added care" variant, which the paper does not use.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

# Ports on the GPU machine, one Ollama server per GPU. Both serve the same
# model library, so either model can run on either port. The host of that
# machine is read from OLLAMA_HOST (a placeholder is kept here).
_OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "ollama-host")
GPU0 = f"http://{_OLLAMA_HOST}:11434"
GPU1 = f"http://{_OLLAMA_HOST}:11435"

# The same two servers seen from the GPU machine itself. A run executed on the
# server addresses these, so no model call crosses the network. Port 11434 is
# shared with other users; the cruise-control runs used GPU 1 only.
LOOPBACK0 = "http://127.0.0.1:11434"
LOOPBACK1 = "http://127.0.0.1:11435"

_URL_ALIASES = {"gpu0": GPU0, "gpu1": GPU1,
                "local0": LOOPBACK0, "local1": LOOPBACK1}


def resolve_url(spec: str) -> str:
    """Turn ``gpu1``/``local1`` or a literal URL into a base URL.

    Keeping this in one place means a run can be moved onto the GPU machine by
    changing one flag, and the URL that was actually used lands in
    ``config.json`` either way.
    """
    if spec in _URL_ALIASES:
        return _URL_ALIASES[spec]
    if spec.startswith("http://") or spec.startswith("https://"):
        return spec.rstrip("/")
    raise ValueError(f"unknown server {spec!r}; use one of "
                     f"{sorted(_URL_ALIASES)} or a full http:// URL")


def reachable(base_url: str, timeout: float = 20.0) -> bool:
    """Whether that server answers ``/api/tags``. Checked before a folder."""
    try:
        list_models(base_url, timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False

# Exact tags, confirmed present on both ports. A wrong tag returns a 404.
NEMOTRON = "nemotron-3.5-lightning:latest"
MUSE = "muse-glimmer:30b"

# Maximum context each model supports, from POST /api/show.
MODEL_CONTEXT_LIMIT = {NEMOTRON: 1_048_576, MUSE: 131_072}

# Defaults chosen so a result is never wrong because a budget ran out. Thinking
# alone reached 4096 output tokens on a 100-token prompt, so a 4096 budget is far
# too small for any thinking setting. These are the floors, not ceilings.
DEFAULT_NUM_PREDICT = 32_768

# Sized profiles. Measured on the hill-cruise task, a control-loop prompt is 174
# to 201 tokens and an answer with thinking off is 15 to 44, so a complete call is
# about 220 tokens. Steady-state latency is flat in num_ctx, measured at 0.31 to
# 0.35 s for nemotron across 2048 to 131072, so an oversized window costs GPU
# memory and model-swap time rather than per-call latency. Size it to the task
# with generous headroom and no more.
CONTROL_NUM_CTX, CONTROL_NUM_PREDICT = 8_192, 1_024        # thinking off
THINKING_NUM_CTX, THINKING_NUM_PREDICT = 65_536, 32_768    # thinking on
CODING_NUM_CTX, CODING_NUM_PREDICT = 131_072, 32_768       # files in the prompt


# Characters per token. Measured 3.08 to 3.84 on filler text for both models.
# CHARS_PER_TOKEN_LOW deliberately understates, so the token estimate it produces
# overstates and the pre-flight guard errs toward refusing to send.
CHARS_PER_TOKEN_LOW = 2.5
# CHARS_PER_TOKEN_HIGH deliberately overstates, so the token count it produces is
# a lower bound that a healthy reply always clears.
CHARS_PER_TOKEN_HIGH = 6.0


def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN_LOW) -> int:
    """Conservative upper estimate of the token count of ``text``."""
    return int(len(text) / chars_per_token) + 1


def min_expected_tokens(text: str) -> int:
    """Lower bound on the token count. A reported count below this means the
    server saw less than was sent, which is truncation."""
    return int(len(text) / CHARS_PER_TOKEN_HIGH)


class OllamaError(RuntimeError):
    """A call that failed in a way the caller must not record as a verdict."""


class ContextOverflow(OllamaError):
    """The prompt did not fit in ``num_ctx``, so the model saw a truncated task.

    This is the failure the whole module exists to catch. A truncated prompt
    produces a real-looking verdict from an evaluator that never saw the code.
    """


class RepetitiveOutput(OllamaError):
    """The model fell into a repetition loop while thinking.

    A small model asked to reason can emit the same block over and over until it
    exhausts the output budget. It burns minutes and yields nothing. Measured on
    this task, `qwen3.5:0.8b` and `qwen3.5:2b` each took about 111 s for one
    proposal against 76 s for the larger `4b`, which is the signature: smaller
    model, longer output. Retrying does not help, since at a fixed temperature
    the same prompt repeats the same loop, so this is raised and NOT retried.
    The caller records the round as producing no usable change.
    """


class EmptyContent(OllamaError):
    """The reply carried no answer, having spent the budget on thinking."""


@dataclass
class OllamaReply:
    content: str
    thinking: str
    prompt_eval_count: int
    eval_count: int
    done_reason: str
    wall_s: float
    attempts: int = 1
    parse_retries: int = 0

    def usage(self) -> dict:
        return {
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "done_reason": self.done_reason,
            "wall_s": round(self.wall_s, 3),
            "attempts": self.attempts,
            "parse_retries": self.parse_retries,
        }


def _post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class OllamaClient:
    """A stateless chat client for one model on one port.

    Every call is a fresh invocation with no carried conversation state.

    Parameters
    ----------
    base_url:
        ``GPU0`` or ``GPU1``.
    model:
        One of ``NEMOTRON`` or ``MUSE``, tag included.
    num_ctx:
        Context window for this call. Set it to cover the whole task. 32768 is a
        reasonable start for control-loop prompts and 131072 for coding tasks
        that carry file contents. A larger value costs GPU memory.
    temperature:
        Required, and may be ``None`` to send nothing and let the model's own
        Modelfile default apply. All five ``qwen3.5`` tags default to
        ``temperature 1``, with ``top_k 20``, ``top_p 0.95`` and
        ``presence_penalty 1.5``. Passing a number overrides only the
        temperature and leaves the rest at their defaults, which is a mixture
        worth being deliberate about. ``None`` is the honest choice when there is
        no measured reason to depart from what the model ships with.
    num_predict:
        Output token budget. Both models spend most of it on thinking, so keep it
        at 4096 or above for anything real.
    retries:
        Attempts for a transport failure or an empty answer. Each retry after an
        empty answer doubles ``num_predict``.
    """

    base_url: str
    model: str
    num_ctx: int
    temperature: Optional[float]
    num_predict: int = DEFAULT_NUM_PREDICT
    timeout: float = 600.0
    retries: int = 3
    top_p: Optional[float] = None
    seed: Optional[int] = None
    chars_per_token: float = CHARS_PER_TOKEN_LOW
    think: Optional[bool] = None
    max_repetition: float = 0.35
    keep_alive: Optional[str] = None
    _post: Callable[[str, dict, float], dict] = field(default=_post, repr=False)

    def __post_init__(self) -> None:
        limit = MODEL_CONTEXT_LIMIT.get(self.model)
        if limit is not None and self.num_ctx > limit:
            raise ValueError(
                f"num_ctx {self.num_ctx} exceeds {self.model} limit {limit}")
        if self.num_predict >= self.num_ctx:
            raise ValueError(
                f"num_predict {self.num_predict} leaves no room in num_ctx "
                f"{self.num_ctx}")
        if self.num_predict > self.num_ctx // 2:
            raise ValueError(
                f"num_predict {self.num_predict} takes more than half of num_ctx "
                f"{self.num_ctx}, leaving too little for the prompt. Raise num_ctx.")

    # ------------------------------------------------------------------ #
    def config(self) -> dict:
        """Everything that must land in ``config.json``."""
        return {
            "base_url": self.base_url,
            "model": self.model,
            "num_ctx": self.num_ctx,
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "top_p": self.top_p,
            "seed": self.seed,
            "endpoint": "/api/chat",
            "chars_per_token": self.chars_per_token,
            "think": self.think,
            "keep_alive": self.keep_alive,
        }

    def _options(self, num_predict: int) -> dict:
        opts: Dict[str, Any] = {
            "num_ctx": self.num_ctx,
            "num_predict": num_predict,
        }
        # A temperature of None sends nothing, so the model's Modelfile default
        # applies. Only override when there is a measured reason to.
        if self.temperature is not None:
            opts["temperature"] = self.temperature
        if self.top_p is not None:
            opts["top_p"] = self.top_p
        if self.seed is not None:
            opts["seed"] = self.seed
        return opts

    def chat(self, system: str, user: str) -> OllamaReply:
        """One stateless call. Raises rather than returning a doubtful answer."""
        messages: List[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})

        num_predict = self.num_predict
        last: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": self._options(num_predict),
            }
            if self.think is not None:
                payload["think"] = self.think
            if self.keep_alive is not None:
                payload["keep_alive"] = self.keep_alive
            # Pre-flight. Refuse to send a prompt that cannot fit, since the
            # server would truncate it and answer as though nothing happened.
            whole = (system or "") + user
            want = estimate_tokens(whole, self.chars_per_token)
            if want + num_predict > self.num_ctx:
                raise ContextOverflow(
                    f"prompt is about {want} tokens and num_predict is "
                    f"{num_predict}, which together exceed num_ctx "
                    f"{self.num_ctx} for {self.model}. The server would truncate "
                    f"silently and still answer. Raise num_ctx or shorten the task.")

            t0 = time.time()
            try:
                raw = self._post(f"{self.base_url}/api/chat", payload, self.timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 20))
                continue
            wall = time.time() - t0

            msg = raw.get("message") or {}
            prompt_tokens = int(raw.get("prompt_eval_count") or 0)
            reply_eval = int(raw.get("eval_count") or 0)

            # (1) Silent truncation, checked after the fact. The server reports
            # the token count of the truncated prompt, so the test is against a
            # client-side lower bound and not against num_ctx.
            floor = min_expected_tokens(whole)
            if prompt_tokens < floor:
                raise ContextOverflow(
                    f"{self.model} reported prompt_eval_count {prompt_tokens} for "
                    f"a prompt of at least {floor} tokens, so the server saw a "
                    f"truncated prompt at num_ctx {self.num_ctx}. This verdict "
                    f"must not be recorded. Raise num_ctx.")
            if prompt_tokens >= self.num_ctx:
                raise ContextOverflow(
                    f"prompt_eval_count {prompt_tokens} reached num_ctx "
                    f"{self.num_ctx} for {self.model}. Raise num_ctx.")

            content = (msg.get("content") or "").strip()
            done_reason = str(raw.get("done_reason") or "")

            # (2) The output budget ran out. A failed call, never a verdict.
            # This fires whether or not any content came back, because a cut-off
            # answer can still parse and still be wrong, and a wrong verdict
            # recorded as real is worse than a retry.
            if done_reason == "length" or not content:
                think_so_far = msg.get("thinking") or ""
                rep_now = max(repetition_score(think_so_far),
                              repetition_score(content))
                if rep_now >= self.max_repetition:
                    raise RepetitiveOutput(
                        f"{self.model} exhausted its output budget repeating one "
                        f"block over {rep_now:.0%} of {len(think_so_far)} thinking "
                        f"characters. Recording no usable change.")
                why = ("output budget exhausted" if done_reason == "length"
                       else f"empty content, done_reason={done_reason!r}")
                last = EmptyContent(f"{why} at num_predict={num_predict}")
                grown = num_predict * 2
                if grown > self.num_ctx // 2:
                    raise OllamaError(
                        f"{self.model} needs more than {num_predict} output tokens "
                        f"and doubling would exceed half of num_ctx {self.num_ctx}. "
                        f"Raise num_ctx, or switch thinking off. Last: {why}")
                num_predict = grown
                continue

            # (3) A repetition loop. Not retried: at a fixed temperature the
            # same prompt reproduces the same loop, so a retry costs the same
            # minutes again for the same nothing.
            think_txt = msg.get("thinking") or ""
            rep = max(repetition_score(think_txt), repetition_score(content))
            if rep >= self.max_repetition:
                raise RepetitiveOutput(
                    f"{self.model} repeated one block over {rep:.0%} of its "
                    f"output ({len(think_txt)} thinking chars, "
                    f"{reply_eval} output tokens). Recording the round as no "
                    f"usable change rather than retrying.")

            return OllamaReply(
                content=content,
                thinking=(msg.get("thinking") or ""),
                prompt_eval_count=prompt_tokens,
                eval_count=int(raw.get("eval_count") or 0),
                done_reason=done_reason,
                wall_s=wall,
                attempts=attempt,
            )
        raise OllamaError(
            f"{self.model} at {self.base_url} failed after {self.retries} "
            f"attempts: {last}")

    def chat_json(self, system: str, user: str,
                  required_keys: Optional[List[str]] = None) -> tuple[dict, OllamaReply]:
        """Call and parse the first JSON object out of ``content``.

        Returns the object and the reply, whose ``parse_retries`` records how
        many answers had to be discarded. Callers record that count, since a
        model that will not follow the output format is a reported outcome and
        not something to hide.
        """
        retries = 0
        last_content = ""
        for _ in range(self.retries):
            reply = self.chat(system, user)
            last_content = reply.content
            obj = extract_json(reply.content)
            if obj is not None and (not required_keys
                                    or all(k in obj for k in required_keys)):
                reply.parse_retries = retries
                return obj, reply
            retries += 1
            user = (user + "\n\nYour previous answer was not the required JSON "
                    "object. Reply with the JSON object alone and nothing else.")
        raise OllamaError(
            f"{self.model} gave no parseable JSON in {self.retries} attempts. "
            f"Last answer began {last_content[:200]!r}")


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def repetition_score(text: str, block: int = 80, min_len: int = 400) -> float:
    """How repetitive ``text`` is, from 0 (all novel) to near 1 (one block over).

    Counts distinct sliding windows against total windows. Highly repetitive text
    revisits the same windows, so the distinct fraction collapses. Short texts
    score 0, since a brief answer cannot be a loop.
    """
    if len(text) < min_len:
        return 0.0
    step = max(1, block // 8)
    windows = [text[i:i + block] for i in range(0, len(text) - block, step)]
    if not windows:
        return 0.0
    return 1.0 - (len(set(windows)) / len(windows))


def extract_json(text: str) -> Optional[dict]:
    """First JSON object in ``text``, tolerating a fenced code block.

    Reasoning models often wrap the answer or precede it with a sentence, so a
    plain ``json.loads`` of the whole reply is not enough.
    """
    if not text:
        return None
    candidates: List[str] = []
    for m in _FENCE.finditer(text):
        candidates.append(m.group(1).strip())
    candidates.append(text.strip())
    # Small models emit backslash-escaped JSON, for example {\"k1\": 0.64}.
    # Those carry perfectly good numbers, and discarding them would bias a
    # measurement toward whichever proposals happen to be well formatted.
    if '\\"' in text:
        candidates.append(text.replace('\\"', '"').strip())

    for chunk in candidates:
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        # Brace matching, for an object embedded in prose.
        start = chunk.find("{")
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(chunk)):
                ch = chunk[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(chunk[start:i + 1])
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
            start = chunk.find("{", start + 1)
    return None


def list_models(base_url: str, timeout: float = 30.0) -> List[str]:
    with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as resp:
        return [m["name"] for m in json.loads(resp.read().decode())["models"]]


def release(model: str, base_url: str, timeout: float = 30.0) -> None:
    """Release this model's slot on that server.

    The machine is shared. A run holds its models warm with ``keep_alive`` so a
    neighbour's load does not evict them mid-loop, and calls this at the end so
    the slot goes back. Only ever call it on a model this run itself loaded.
    """
    try:
        _post(f"{base_url}/api/generate", {"model": model, "keep_alive": 0}, timeout)
    except Exception:  # noqa: BLE001
        pass


def control_client(model: str, base_url: str, *, temperature: Optional[float],
                   think: bool = False, **kw) -> "OllamaClient":
    """A correctly sized client for the control task.

    Picks the context and output budget from ``think``, so no caller has to
    remember that a thinking setting needs a budget thirty times larger.
    Measured: thinking reached 14836 output tokens on a 180-token prompt, while
    the same prompt with thinking off answered in 15 to 44.
    """
    ctx, npred = ((THINKING_NUM_CTX, THINKING_NUM_PREDICT) if think
                  else (CONTROL_NUM_CTX, CONTROL_NUM_PREDICT))
    kw.setdefault("keep_alive", "30m")
    return OllamaClient(base_url=base_url, model=model, num_ctx=ctx,
                        temperature=temperature, num_predict=npred, think=think,
                        **kw)
