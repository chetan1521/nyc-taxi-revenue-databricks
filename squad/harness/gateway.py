"""SQL gateway: the only path from an agent to data.

Agents see four temporary views, created by the harness and never by agents:
    raw_trips  the source Delta table, pinned to one version (profiler only)
    zones      zone lookup
    trips      source normalised to contract column names via the approved column map
    candidate  the builder's stored output (verifier only)
Every agent query passes the SQL guard, is charged to the budget, has a timeout, has its
result capped before it can reach a model, and is recorded in the trace.
"""

from __future__ import annotations

import datetime as dt
import decimal
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from pyspark.errors import PySparkException

from squad.errors import GuardrailViolation, SquadError
from squad.harness.budget import BudgetGovernor
from squad.harness.sql_guard import check_sql
from squad.harness.trace import Tracer

AGENT_TABLES: dict[str, set[str]] = {
    "profiler": {"raw_trips", "zones"},
    "builder": {"trips", "zones"},
    "verifier": {"trips", "zones", "candidate"},
}


@dataclass
class QueryResult:
    call_id: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool

    def as_records(self) -> list[dict[str, Any]]:
        return [dict(zip(self.columns, r)) for r in self.rows]

    def scalar(self) -> Any:
        return self.rows[0][0] if self.rows else None


class SqlGateway:
    def __init__(self, spark, source_sql: str, zones_table: str, tracer: Tracer, budget: BudgetGovernor,
                 sql_limits: dict[str, Any]):
        self.spark = spark
        self.tracer = tracer
        self.budget = budget
        self.timeout_s = sql_limits["query_timeout_seconds"]
        self.max_rows = sql_limits["max_rows_to_agent"]
        spark.conf.set("spark.sql.session.timeZone", "UTC")
        spark.sql(source_sql).createOrReplaceTempView("raw_trips")
        spark.table(zones_table).createOrReplaceTempView("zones")

    # ---- harness-only operations (never exposed to agents) --------------
    def create_trips_view(self, select_list: list[str]) -> None:
        self.spark.sql("SELECT " + ", ".join(select_list) + " FROM raw_trips").createOrReplaceTempView("trips")
        self.tracer.event("gateway.view", view="trips", select_list=select_list)

    def register_candidate(self, df) -> None:
        df.createOrReplaceTempView("candidate")
        self.tracer.event("gateway.view", view="candidate")

    # ---- agent-facing tools ----------------------------------------------
    def schema(self, agent: str) -> tuple[list[tuple[str, str]], str]:
        """Column names and types of the source."""
        if "raw_trips" not in AGENT_TABLES.get(agent, set()):
            raise GuardrailViolation(f"agent '{agent}' may not read the source schema")
        call_id = self.tracer.next_id("c")
        cols = list(self.spark.table("raw_trips").dtypes)
        self.tracer.event("tool.sql", call_id=call_id, agent=agent, purpose="read source schema", status="ok",
                          duration_ms=0, rows=cols)
        return cols, call_id

    def query(self, agent: str, sql: str, purpose: str) -> QueryResult:
        def take(df):
            rows = df.limit(self.max_rows + 1).collect()
            return df.columns, [tuple(_py(v) for v in r) for r in rows]

        call_id, (columns, rows) = self._run(agent, sql, purpose, take)
        return QueryResult(call_id, columns, rows[:self.max_rows], len(rows) > self.max_rows)

    def query_into(self, agent: str, sql: str, purpose: str, sink: Callable[[Any], Any]) -> tuple[str, Any]:
        """Run an agent's SQL and hand the full result to a harness function (used to store the
        builder's output). The agent itself never sees the rows."""
        return self._run(agent, sql, purpose, sink)

    def _run(self, agent: str, sql: str, purpose: str, consume: Callable[[Any], Any]) -> tuple[str, Any]:
        call_id = self.tracer.next_id("c")
        allowed = AGENT_TABLES.get(agent)
        if allowed is None:
            raise GuardrailViolation(f"unknown agent '{agent}' has no SQL access")
        try:
            check_sql(sql, allowed)
        except GuardrailViolation as e:
            self.tracer.event("guardrail", call_id=call_id, agent=agent, sql=sql, purpose=purpose, blocked=str(e))
            raise
        self.budget.charge_sql(agent)

        tag = f"squad-{self.tracer.run_id}-{call_id}"
        self.spark.addTag(tag)
        timer = threading.Timer(self.timeout_s, self.spark.interruptTag, args=[tag])
        timer.daemon = True
        start = time.time()
        timer.start()
        try:
            result = consume(self.spark.sql(sql))
        except PySparkException as e:
            self.tracer.event("tool.sql", call_id=call_id, agent=agent, purpose=purpose, sql=sql, status="error",
                              error=str(e)[:500], duration_ms=int((time.time() - start) * 1000))
            raise SquadError(f"SQL error in {call_id}: {str(e)[:300]}") from e
        finally:
            timer.cancel()
            self.spark.removeTag(tag)
        preview = result[1][:5] if isinstance(result, tuple) and len(result) == 2 else result
        self.tracer.event("tool.sql", call_id=call_id, agent=agent, purpose=purpose, sql=sql, status="ok",
                          duration_ms=int((time.time() - start) * 1000), rows=preview)
        return call_id, result


def _py(v: Any) -> Any:
    """Plain Python values for JSON and model context."""
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, float) and v != v:  # NaN
        return None
    if isinstance(v, (dt.datetime, dt.date)):
        return v.isoformat()
    return v
