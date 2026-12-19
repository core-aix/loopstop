"""A local-model client with the ``ClaudeClient`` surface for the coding roles.

The coding roles in ``bigcodebench.roles`` take a client whose ``chat`` returns the
reply text, whose ``chat_json`` returns the parsed object, and whose ``last``
holds per-call metadata for the record. This wraps ``VLLMClient`` in exactly
that surface so the roles run unchanged against Qwen3.5 on the cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from harness.models.claude_cli import ClaudeError, extract_json
from harness.models.ollama import CODING_NUM_CTX, CODING_NUM_PREDICT
from harness.models.vllm_client import VLLMClient


@dataclass
class LocalTextClient:
    model: str
    base_url: str
    temperature: Optional[float] = None
    think: bool = False
    num_ctx: int = CODING_NUM_CTX
    num_predict: int = 8192
    timeout: float = 900.0
    last: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._client = VLLMClient(
            base_url=self.base_url, model=self.model, num_ctx=self.num_ctx,
            temperature=self.temperature,
            num_predict=(CODING_NUM_PREDICT if self.think else self.num_predict),
            think=self.think, timeout=self.timeout)

    def chat(self, system: str, user: str) -> str:
        reply = self._client.chat(system, user)
        self.last = {"cost_usd": 0.0, "model": self.model, "backend": "vllm",
                     "prompt_tokens": reply.prompt_eval_count,
                     "completion_tokens": reply.eval_count,
                     "thinking_chars": len(reply.thinking or ""),
                     "wall_s": round(reply.wall_s, 3), "attempts": reply.attempts,
                     "done_reason": reply.done_reason}
        return reply.content

    def chat_json(self, system: str, user: str, required_keys=()) -> Any:
        obj, reply = self._client.chat_json(system, user, list(required_keys) or None)
        self.last = {"cost_usd": 0.0, "model": self.model, "backend": "vllm",
                     "prompt_tokens": reply.prompt_eval_count,
                     "completion_tokens": reply.eval_count,
                     "wall_s": round(reply.wall_s, 3),
                     "parse_retries": reply.parse_retries}
        for k in required_keys:
            if k not in obj:
                raise ClaudeError(f"reply missing {k!r}: {str(obj)[:200]}")
        return obj
