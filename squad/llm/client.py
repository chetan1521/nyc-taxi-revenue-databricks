"""LLMClient: the only way an agent reaches a model.

Per call, in order:
 1. run budget check (call count, tokens, wall clock);
 2. provider call;
 3. tokens recorded to the run budget;
 4. full prompt, raw response, tokens and latency recorded in the trace;
 5. JSON extraction + schema validation; one re-ask with the error on failure, then fail closed.
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from squad.errors import InvalidModelOutput
from squad.harness.budget import BudgetGovernor
from squad.harness.trace import Tracer
from squad.llm.providers import Provider

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Find the JSON object in a model reply (models wrap it in prose or code fences)."""
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for c in candidates:
        start, end = c.find("{"), c.rfind("}")
        if start != -1 and end > start:
            try:
                # strict=False tolerates raw newlines inside strings (common when models emit SQL)
                return json.loads(c[start:end + 1], strict=False)
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON object found in the reply")


class LLMClient:
    def __init__(self, provider: Provider, model_id: str, budget: BudgetGovernor, tracer: Tracer,
                 llm_limits: dict[str, Any], max_reasks: int = 1):
        self.provider = provider
        self.model_id = model_id
        self.budget = budget
        self.tracer = tracer
        self.max_tokens = int(llm_limits["max_output_tokens"])
        self.temperature = float(llm_limits["temperature"])
        self.max_reasks = max_reasks

    def _one_call(self, agent: str, purpose: str, system: str, user: str, mock_context: Any,
                  reask_of: str | None) -> tuple[str, str]:
        self.budget.authorise_llm_call()
        call_id = self.tracer.next_id("l")
        base = dict(call_id=call_id, agent=agent, purpose=purpose, model_id=self.model_id, reask_of=reask_of,
                    system=system, user=user)
        try:
            r = self.provider.complete(self.model_id, system, user, self.max_tokens, self.temperature, mock_context)
        except Exception as e:
            self.tracer.event("tool.llm", status="error", error=f"{type(e).__name__}: {str(e)[:300]}", **base)
            raise
        self.budget.record_llm_call(r.tokens_in, r.tokens_out)
        self.tracer.event("tool.llm", status="ok", response=r.text, tokens_in=r.tokens_in, tokens_out=r.tokens_out,
                          latency_ms=r.latency_ms, **base)
        return r.text, call_id

    def call(self, agent: str, purpose: str, system: str, user: str, schema: type[T],
             mock_context: Any = None) -> tuple[T, str]:
        """Return (validated output, call_id of the accepted response)."""
        text, call_id = self._one_call(agent, purpose, system, user, mock_context, None)
        for attempt in range(self.max_reasks + 1):
            try:
                parsed = schema.model_validate(extract_json(text))
                self.tracer.event("llm.validated", call_id=call_id, agent=agent, schema=schema.__name__, valid=True)
                return parsed, call_id
            except (ValueError, ValidationError) as e:
                err = str(e)[:500]
                self.tracer.event("llm.validated", call_id=call_id, agent=agent, schema=schema.__name__,
                                  valid=False, error=err)
                if attempt >= self.max_reasks:
                    raise InvalidModelOutput(f"{agent}/{purpose}: invalid output after {attempt + 1} attempt(s): {err[:200]}") from e
                reask_user = (f"{user}\n\nYour previous reply could not be used: {err[:300]}\n"
                              "Reply again with ONLY a single valid JSON object matching the required format.")
                text, call_id = self._one_call(agent, purpose, system, reask_user, mock_context, call_id)
        raise InvalidModelOutput("unreachable")
