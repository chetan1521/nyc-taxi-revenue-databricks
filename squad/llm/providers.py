"""Model providers: a Databricks model serving endpoint, or an offline mock."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from squad.errors import ModelCallFailed


@dataclass
class ProviderReply:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: int


class Provider(Protocol):
    def complete(self, model_id: str, system: str, user: str, max_tokens: int, temperature: float,
                 mock_context: Any = None) -> ProviderReply: ...


def _text(content: Any) -> str:
    """Chat replies are a string, or a list of parts for reasoning models. Keep only the answer text."""
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


class DatabricksProvider:
    """Calls /serving-endpoints/<name>/invocations. Inside a notebook or job the Databricks SDK
    signs in as the current user, so no token is ever stored in this project."""

    def __init__(self, client: Any = None):
        if client is None:
            from databricks.sdk import WorkspaceClient
            client = WorkspaceClient()
        self.client = client

    def complete(self, model_id, system, user, max_tokens, temperature, mock_context=None) -> ProviderReply:
        body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "max_tokens": max_tokens, "temperature": temperature}
        start = time.time()
        path = f"/serving-endpoints/{model_id}/invocations"
        try:
            try:
                r = self.client.api_client.do("POST", path, body=body)
            except Exception as e:
                if "temperature" not in str(e).lower():
                    raise
                body.pop("temperature")  # some reasoning models don't accept it
                r = self.client.api_client.do("POST", path, body=body)
            text = _text(r["choices"][0]["message"]["content"])
        except Exception as e:
            raise ModelCallFailed(f"{model_id}: {type(e).__name__}: {str(e)[:300]}") from e
        usage = r.get("usage") or {}
        return ProviderReply(text, int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
                             int((time.time() - start) * 1000))


class MockProvider:
    """Deterministic stand-in: tests the harness without a model. Not evidence about any LLM."""

    def __init__(self, responders: dict[str, Callable[[str, Any], str]]):
        self.responders = responders

    def complete(self, model_id, system, user, max_tokens, temperature, mock_context=None) -> ProviderReply:
        purpose = (mock_context or {}).get("purpose")
        if purpose not in self.responders:
            raise ModelCallFailed(f"mock has no responder for '{purpose}'")
        return ProviderReply(self.responders[purpose](purpose, mock_context), 0, 0, 0)
