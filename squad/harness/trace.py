"""Run trace: every SQL call, model call, check, decision and guardrail hit.

Events are buffered in memory and appended to the `pipeline_trace` Delta table at the end of
each step. They are written by the harness wrappers, never by agents.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Callable

_SECRETS = [re.compile(r"dapi[0-9a-f]{32}[-0-9]*"), re.compile(r"AKIA[0-9A-Z]{16}"),
            re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{20,}")]


def redact(text: str) -> str:
    for p in _SECRETS:
        text = p.sub("[REDACTED]", text)
    return text


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Tracer:
    def __init__(self, run_id: str, sink: Callable[[list[tuple]], None] | None = None,
                 listener: Callable[[dict], None] | None = None):
        self.run_id = run_id
        self.sink = sink            # receives (run_id, seq, ts, type, payload_json) rows
        self.listener = listener    # live log
        self.events: list[dict[str, Any]] = []
        self._pending: list[tuple] = []
        self.counters = {"seq": 0, "c": 0, "l": 0}

    def restore(self, counters: dict[str, int] | None) -> None:
        """Continue numbering after a resume, so ids stay unique within one run."""
        self.counters.update(counters or {})

    def next_id(self, prefix: str) -> str:
        self.counters[prefix] += 1
        return f"{prefix}{self.counters[prefix]}"

    def event(self, type_: str, **fields: Any) -> None:
        self.counters["seq"] += 1
        payload = redact(json.dumps(fields, default=str, ensure_ascii=False))
        rec = {"type": type_, **json.loads(payload)}
        self.events.append(rec)
        self._pending.append((self.run_id, self.counters["seq"], time.time(), type_, payload))
        if self.listener:
            try:
                self.listener(rec)
            except Exception:  # noqa: BLE001 - logging must never break a run
                pass

    def flush(self) -> None:
        if self.sink and self._pending:
            self.sink(self._pending)
        self._pending = []


def console(rec: dict[str, Any]) -> None:
    """One readable line per important event, for notebook output."""
    t = rec["type"]
    if t == "step":
        print(f"\n== {rec['name']} (attempt {rec.get('attempt', 0)})")
    elif t == "tool.sql":
        print(f"  sql  {rec['agent']:<9}{rec['purpose']}: {rec['status']} ({rec['duration_ms']} ms)")
    elif t == "tool.llm":
        print(f"  llm  {rec['agent']:<9}{rec['purpose']}: {rec['status']} [{rec['model_id']}]")
    elif t == "check":
        print(f"  {'ok  ' if rec['passed'] else 'FAIL'} {rec['name']}  expected={rec['expected']} actual={rec['actual']}")
    elif t == "drift.finding" and rec["rule_action"] != "INFO":
        print(f"  drift {rec['rule_action']}: {rec['detail']}")
    elif t == "guardrail":
        print(f"  BLOCKED {rec['agent']}: {rec['blocked']}")
    elif t == "decision" and rec.get("decision_point") in ("drift_overall", "repair_loop", "publish_gate"):
        shown = {k: rec[k] for k in ("proceed", "action", "failed", "publish") if k in rec}
        print(f"  decision {rec['decision_point']}: {shown}")
    elif t == "error":
        print(f"  ERROR {rec['category']}: {rec['message'][:200]}")
