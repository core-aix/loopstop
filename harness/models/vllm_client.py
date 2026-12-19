"""A stateless chat client for a vLLM server, with the ``OllamaClient`` surface.

The cluster serves ``Qwen3.5-4B`` and ``Qwen3.5-9B`` through vLLM's
OpenAI-compatible endpoint. Every harness role takes a client with ``chat``,
``chat_json``, ``config``, ``model``, ``base_url``, ``num_ctx`` and
``temperature``, and returns an ``OllamaReply``, so this class keeps exactly
that surface and the roles run unchanged on either backend.

Differences from the Ollama endpoint that matter for the record.

* vLLM refuses a prompt that does not fit ``max_model_len`` with a 400, so there
  is no silent truncation to guard against. The character pre-flight is kept so
  a too-long prompt is refused before the call and recorded the same way.
* Thinking is switched off through ``chat_template_kwargs``, the mechanism the
  Qwen3 chat template exposes, and the reasoning text comes back in
  ``message.reasoning_content`` when the server runs a reasoning parser. Both
  land in ``OllamaReply.thinking`` so the call log has the same fields.
* ``usage.prompt_tokens`` and ``usage.completion_tokens`` are exact counts from
  the model's own tokenizer, and ``completion_tokens`` covers thinking and the
  answer together, as ``eval_count`` does on Ollama.
* Sending no temperature lets the server apply the model's own
  ``generation_config.json``, which is what ``temperature=None`` means here as
  it does for Ollama's Modelfile default.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from harness.models.ollama import (
    CHARS_PER_TOKEN_LOW, CONTROL_NUM_CTX, CONTROL_NUM_PREDICT, THINKING_NUM_CTX,
    THINKING_NUM_PREDICT, ContextOverflow, EmptyContent, OllamaError, OllamaReply,
    RepetitiveOutput, estimate_tokens, extract_json, repetition_score)


def _post(url: str, payload: dict, timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def list_models(base_url: str, timeout: float = 30.0) -> List[str]:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=timeout) as resp:
        return [m["id"] for m in json.loads(resp.read().decode())["data"]]


def reachable(base_url: str, timeout: float = 20.0) -> bool:
    try:
        list_models(base_url, timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


@dataclass
class VLLMClient:
    base_url: str
    model: str
    num_ctx: int
    temperature: Optional[float]
    num_predict: int = CONTROL_NUM_PREDICT
    timeout: float = 600.0
    retries: int = 3
    top_p: Optional[float] = None
    seed: Optional[int] = None
    chars_per_token: float = CHARS_PER_TOKEN_LOW
    think: Optional[bool] = None
    max_repetition: float = 0.35
    keep_alive: Optional[str] = None      # accepted for interface parity, unused
    _post: Callable[[str, dict, float], dict] = field(default=_post, repr=False)

    def config(self) -> dict:
        return {
            "base_url": self.base_url, "model": self.model, "num_ctx": self.num_ctx,
            "temperature": self.temperature, "num_predict": self.num_predict,
            "top_p": self.top_p, "seed": self.seed,
            "endpoint": "/v1/chat/completions", "backend": "vllm",
            "chars_per_token": self.chars_per_token, "think": self.think,
        }

    def _payload(self, messages: List[dict], num_predict: int) -> dict:
        p: Dict[str, Any] = {"model": self.model, "messages": messages,
                             "max_tokens": num_predict, "stream": False}
        if self.temperature is not None:
            p["temperature"] = self.temperature
        if self.top_p is not None:
            p["top_p"] = self.top_p
        if self.seed is not None:
            p["seed"] = self.seed
        if self.think is not None:
            p["chat_template_kwargs"] = {"enable_thinking": bool(self.think)}
        return p

    def chat(self, system: str, user: str) -> OllamaReply:
        messages: List[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        whole = (system or "") + user
        num_predict = self.num_predict
        last: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            want = estimate_tokens(whole, self.chars_per_token)
            if want + num_predict > self.num_ctx:
                raise ContextOverflow(
                    f"prompt is about {want} tokens and num_predict is "
                    f"{num_predict}, which together exceed num_ctx {self.num_ctx} "
                    f"for {self.model}. Raise num_ctx or shorten the task.")
            t0 = time.time()
            try:
                raw = self._post(f"{self.base_url}/v1/chat/completions",
                                 self._payload(messages, num_predict), self.timeout)
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", "replace")[:500]
                if exc.code == 400 and "maximum context length" in body:
                    raise ContextOverflow(f"{self.model}: {body}") from exc
                last = OllamaError(f"HTTP {exc.code}: {body}")
                time.sleep(min(2 ** attempt, 20))
                continue
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 20))
                continue
            wall = time.time() - t0
            choice = (raw.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            usage = raw.get("usage") or {}
            content = (msg.get("content") or "").strip()
            thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish = str(choice.get("finish_reason") or "")
            if finish == "length" or not content:
                rep_now = max(repetition_score(thinking), repetition_score(content))
                if rep_now >= self.max_repetition:
                    raise RepetitiveOutput(
                        f"{self.model} exhausted its output budget repeating one "
                        f"block over {rep_now:.0%} of {len(thinking)} thinking "
                        f"characters. Recording no usable change.")
                why = ("output budget exhausted" if finish == "length"
                       else f"empty content, finish_reason={finish!r}")
                last = EmptyContent(f"{why} at num_predict={num_predict}")
                grown = num_predict * 2
                if grown > self.num_ctx // 2:
                    raise OllamaError(
                        f"{self.model} needs more than {num_predict} output tokens "
                        f"and doubling would exceed half of num_ctx {self.num_ctx}. "
                        f"Last: {why}")
                num_predict = grown
                continue
            rep = max(repetition_score(thinking), repetition_score(content))
            if rep >= self.max_repetition:
                raise RepetitiveOutput(
                    f"{self.model} repeated one block over {rep:.0%} of its output.")
            return OllamaReply(
                content=content, thinking=thinking,
                prompt_eval_count=int(usage.get("prompt_tokens") or 0),
                eval_count=int(usage.get("completion_tokens") or 0),
                done_reason=("stop" if finish == "stop" else finish),
                wall_s=wall, attempts=attempt)
        raise OllamaError(
            f"{self.model} at {self.base_url} failed after {self.retries} "
            f"attempts: {last}")

    def chat_json(self, system: str, user: str,
                  required_keys: Optional[List[str]] = None) -> tuple[dict, OllamaReply]:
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


def control_client(model: str, base_url: str, *, temperature: Optional[float],
                   think: bool = False, **kw) -> VLLMClient:
    """A correctly sized client for a control-style task, as ``ollama.control_client``."""
    ctx, npred = ((THINKING_NUM_CTX, THINKING_NUM_PREDICT) if think
                  else (CONTROL_NUM_CTX, CONTROL_NUM_PREDICT))
    kw.pop("keep_alive", None)
    return VLLMClient(base_url=base_url, model=model, num_ctx=ctx,
                      temperature=temperature, num_predict=npred, think=think, **kw)


def release(model: str, base_url: str, timeout: float = 30.0) -> None:
    """Nothing to release on vLLM, whose models stay loaded for the job."""
