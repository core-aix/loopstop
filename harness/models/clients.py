"""Pick the backend from the server URL, so a runner needs no backend flag.

``--server`` names an Ollama alias or a URL. A URL that answers ``/v1/models``
is vLLM, one that answers ``/api/tags`` is Ollama. The choice is cached per URL
and recorded through ``client.config()["backend"]`` in ``config.json``.
"""

from __future__ import annotations

from typing import Dict, Optional

from harness.models import ollama, vllm_client

_BACKEND: Dict[str, str] = {}


def backend_for(base_url: str) -> str:
    if base_url not in _BACKEND:
        if vllm_client.reachable(base_url):
            _BACKEND[base_url] = "vllm"
        elif ollama.reachable(base_url):
            _BACKEND[base_url] = "ollama"
        else:
            raise RuntimeError(f"no Ollama or vLLM server answers at {base_url}")
    return _BACKEND[base_url]


def control_client(model: str, base_url: str, *, temperature: Optional[float],
                   think: bool = False, **kw):
    mod = vllm_client if backend_for(base_url) == "vllm" else ollama
    return mod.control_client(model, base_url, temperature=temperature,
                              think=think, **kw)


def release(model: str, base_url: str) -> None:
    mod = vllm_client if backend_for(base_url) == "vllm" else ollama
    mod.release(model, base_url)


resolve_url = ollama.resolve_url
