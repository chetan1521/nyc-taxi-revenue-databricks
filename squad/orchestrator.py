"""LangGraph orchestration of the squad on Databricks.

    ingest -> profile -> build -> verify -> publish
                 |         |        |
                 |         v        v
                 |      retry_gate (bounded) -> build
                 v         v
               refuse <----+

- State holds only small, serialisable facts; data stays in Delta tables.
- After every step the state is appended to the `pipeline_steps` Delta table together with the
  next step. A stopped run continues from there when started again on the same input.
- Every step is wrapped: any exception becomes a refusal (fail closed). If the step can't be
  saved, the run stops with an error rather than continuing unrecorded.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from squad.agents.builder import BuilderAgent, BuilderInput, contract_summary
from squad.agents.profiler import ProfilerAgent
from squad.agents.verifier import VerifierAgent, VerifierInput, sanitised_feedback
from squad.config import BASELINE_PATH, CONFIG_DIR, Limits, load_limits
from squad.contract import CONTRACT_PATH, Contract, load_contract
from squad.drift.baseline import load_baseline
from squad.drift.models import Baseline, DriftDecision
from squad.errors import GuardrailViolation, IntegrityError, SquadError
from squad.harness import policy
from squad.harness.budget import BudgetGovernor
from squad.harness.gateway import SqlGateway
from squad.harness.trace import Tracer, console, sha256_text
from squad.harness.validate import output_schema_errors
from squad.llm.client import LLMClient
from squad.llm.providers import DatabricksProvider, MockProvider
from squad.llm.roles import MOCK_RESPONDERS, make_llm_proposer, make_llm_reviewer, make_llm_writer
from squad.store import DeltaStore, safe

REQUIRED_CHECKS = {
    "output_columns", "grain_unique", "trip_count_conservation", "fare_total", "tip_total", "revenue_total",
    "revenue_row_identity", "gross_billed_total", "negative_trips_total", "no_nulls", "per_payment_type",
    "per_zone_trips", "zone_integrity", "payment_labels", "revenue_per_trip_sanity",
}

# What a person should do next, by refusal category.
HUMAN_ACTIONS = {
    "drift_stop": "Read the reason, then confirm units, columns and completeness of the file with the data owner. "
                  "If the change is intended, update config/contract.yaml or rebuild the baseline.",
    "repair_exhausted": "The builder couldn't pass verification. Inspect the failed checks in pipeline_trace.",
    "review_rejected": "Every data check passed; only the model reviewer objected. Read its concerns and decide.",
    "no_progress": "The builder repeated a rejected output. Inspect the failed checks in pipeline_trace.",
    "budget_exceeded": "A run budget was exceeded. Run again, or raise the limit in config/limits.yaml if justified.",
    "invalid_model_output": "The model returned unusable output. Run again or use a different model endpoint.",
    "model_call_failed": "The model endpoint failed. Check its name and availability, then run again.",
    "integrity_error": "The source or configuration changed during the run. Run again.",
    "guardrail_violation": "An agent attempted a forbidden action. Inspect the guardrail events in pipeline_trace.",
    "internal_error": "An unexpected error occurred. Inspect the error event in pipeline_trace.",
}


class SquadState(TypedDict, total=False):
    run_id: str
    month: str
    label: str
    model_id: str
    source_table: str
    source_version: int
    hashes: dict
    drift: dict
    attempt: int
    feedback: list
    previous_sql: str | None
    candidate_hash: str | None
    verdict: dict | None
    attempt_history: list
    refusal: dict | None
    status: str
    budget: dict
    counters: dict
    seq: int
    resume_at: str


@dataclass
class Runtime:
    """Live objects for one run. They stay out of the saved state and are rebuilt on resume."""
    store: DeltaStore
    model_id: str
    tracer: Tracer
    contract: Contract
    baseline: Baseline
    limits: Limits
    provider: Any = None
    writer: Any = None                      # tests can inject a deliberately wrong builder
    after_step: Callable[[str], None] | None = None   # tests use this to stop a run midway
    _gw: SqlGateway | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.budget = BudgetGovernor(self.limits.run, self.limits.sql)
        if self.provider is None:
            self.provider = MockProvider(MOCK_RESPONDERS) if self.model_id == "mock" else DatabricksProvider()
        self.llm = LLMClient(self.provider, self.model_id, self.budget, self.tracer, self.limits.llm,
                             self.limits.run["max_invalid_output_reasks"])

    def gateway(self, state: dict) -> SqlGateway:
        if self._gw is None:
            pinned = f"SELECT * FROM {state['source_table']} VERSION AS OF {int(state['source_version'])}"
            self._gw = SqlGateway(self.store.spark, pinned, self.store.t("zones"), self.tracer, self.budget,
                                  self.limits.sql)
            if (state.get("drift") or {}).get("proceed"):
                self.apply_drift(state["drift"])
        return self._gw

    def apply_drift(self, drift: dict) -> None:
        dec = DriftDecision.model_validate(drift["decision"])
        self._gw.create_trips_view(policy.trips_view_select(self.contract, dec, drift.get("vendor_physical")))

    def input_hashes(self, source_table: str) -> dict[str, str]:
        files = {"contract": CONTRACT_PATH, "limits": CONFIG_DIR / "limits.yaml"}
        return {"source": self.store.source_version(source_table)[0],
                "zones": self.store.source_version(self.store.t("zones"))[0],
                "baseline": sha256_text(self.baseline.model_dump_json()),
                **{k: sha256_text(p.read_text(encoding="utf-8")) for k, p in files.items()}}


# ------------------------------------------------------------------ steps

def ingest(state: dict, rt: Runtime) -> dict:
    hashes = rt.input_hashes(state["source_table"])
    _, version = rt.store.source_version(state["source_table"])
    rt.tracer.event("run.start", month=state["month"], label=state["label"], model_id=state["model_id"],
                    source=state["source_table"], source_version=version, input_hashes=hashes,
                    baseline_months=rt.baseline.reference_months)
    return {"hashes": hashes, "source_version": version, "attempt": 0, "feedback": [], "attempt_history": []}


def profile(state: dict, rt: Runtime) -> dict:
    gw = rt.gateway(state)
    r = ProfilerAgent(gw, rt.contract, rt.baseline, rt.tracer, make_llm_proposer(rt.llm, rt.baseline)).run(state["month"])
    drift = {"proceed": r.decision.proceed, "decision": r.decision.model_dump(mode="json"),
             "findings": [f.model_dump(mode="json") for f in r.findings], "vendor_physical": r.vendor_physical}
    if not r.decision.proceed:
        return {"drift": drift, "refusal": {"category": "drift_stop", "step": "profile",
                                            "reason": "Data change that can't be safely handled: "
                                                      + "; ".join(r.decision.stop_reasons)}}
    rt.apply_drift(drift)
    return {"drift": drift}


def build(state: dict, rt: Runtime) -> dict:
    gw = rt.gateway(state)
    attempt = state.get("attempt", 0) + 1
    max_rows = rt.limits.sql["max_output_rows"]

    def sink(df) -> dict:
        errors = output_schema_errors(df.dtypes, rt.contract)
        if errors:
            return {"errors": errors, "hash": None}
        rt.store.save_candidate(df, state["run_id"], attempt, max_rows)
        digest, rows = rt.store.candidate_hash(state["run_id"], attempt)
        if rows == 0:
            errors = ["output has no rows"]
        elif rows > max_rows:
            errors = [f"output has more than {max_rows} rows; aggregate to one row per zone and payment type"]
        return {"errors": errors, "hash": digest, "rows": rows}

    inp = BuilderInput(month=state["month"], attempt=attempt, contract_summary=contract_summary(rt.contract),
                       payment_labels=rt.contract.domains.payment_type, feedback=state.get("feedback") or [],
                       previous_sql=state.get("previous_sql"))
    try:
        res = BuilderAgent(gw, rt.tracer, rt.writer or make_llm_writer(rt.llm)).run(inp, sink)
    except SquadError as e:
        # a broken or forbidden query is a failed attempt, not a crash; it uses up a retry
        if not (isinstance(e, GuardrailViolation) or str(e).startswith("SQL error")):
            raise
        return {"attempt": attempt, "candidate_hash": None, "previous_sql": getattr(e, "sql", None),
                "verdict": _build_failure("query_runs", "a valid query", str(e)[:300]),
                "feedback": [f"query_runs failed ({e.category}): {str(e)[:300]}"]}
    if res.stored["errors"]:
        errs = res.stored["errors"]
        return {"attempt": attempt, "candidate_hash": None, "previous_sql": res.sql,
                "verdict": _build_failure("output_columns", list(rt.contract.output.columns), errs),
                "feedback": [f"output_schema failed (schema): {e}" for e in errs]}
    if state.get("candidate_hash") == res.stored["hash"]:
        return {"attempt": attempt, "refusal": {"category": "no_progress", "step": "build", "reason":
                f"attempt {attempt} produced the same output as the rejected attempt {attempt - 1}"}}
    return {"attempt": attempt, "candidate_hash": res.stored["hash"], "previous_sql": res.sql, "verdict": None}


def _build_failure(name: str, expected: Any, actual: Any) -> dict:
    return {"accept": False, "stage": "build", "candidate_hash": None,
            "checks": [{"name": name, "passed": False, "expected": expected, "actual": actual}]}


def verify(state: dict, rt: Runtime) -> dict:
    gw = rt.gateway(state)
    gw.register_candidate(rt.store.candidate(state["run_id"], state["attempt"]))
    v = VerifierAgent(gw, rt.tracer, reviewer=make_llm_reviewer(rt.llm)).run(
        VerifierInput(month=state["month"], contract=rt.contract))
    verdict = {"accept": v.accept, "stage": "verify", "candidate_hash": state["candidate_hash"],
               "checks": [{"name": c.name, "category": c.category, "passed": c.passed, "expected": c.expected,
                           "actual": c.actual, "evidence": c.evidence} for c in v.checks], "reviewer": v.reviewer}
    return {"verdict": verdict, "feedback": sanitised_feedback(v)}


def retry_gate(state: dict, rt: Runtime) -> dict:
    verdict = state["verdict"]
    failed = [c["name"] for c in verdict["checks"] if not c["passed"]]
    history = list(state.get("attempt_history") or []) + [{"attempt": state["attempt"], "failed": failed}]
    refusal = None
    if failed == ["llm_review"]:
        # the numbers reconcile and only the model objected: rebuilding can't help, so ask a person
        concerns = (verdict.get("reviewer") or {}).get("concerns") or ["(no concerns given)"]
        refusal = {"category": "review_rejected", "step": "retry_gate",
                   "reason": "all data checks passed but the model reviewer objected: " + "; ".join(concerns)}
    elif state["attempt"] >= rt.limits.run["max_build_attempts"]:
        refusal = {"category": "repair_exhausted", "step": "retry_gate",
                   "reason": f"still failing after {state['attempt']} attempts; failed checks: {failed}"}
    rt.tracer.event("decision", decision_point="repair_loop", action="refuse" if refusal else "retry", failed=failed,
                    feedback=state.get("feedback"))
    return {"attempt_history": history, **({"refusal": refusal} if refusal else {})}


def publish_gates(state: dict, rt: Runtime) -> list[dict]:
    v = state.get("verdict") or {}
    ran = {c["name"] for c in v.get("checks", [])}
    stored, _ = rt.store.candidate_hash(state["run_id"], state["attempt"])
    now = rt.input_hashes(state["source_table"])
    changed = [k for k, h in state["hashes"].items() if now.get(k) != h]
    return [
        {"gate": "drift_decision_allows", "pass": bool((state.get("drift") or {}).get("proceed"))},
        {"gate": "verifier_accepted", "pass": bool(v.get("accept"))},
        {"gate": "verdict_is_for_this_output",
         "pass": bool(v.get("candidate_hash")) and v["candidate_hash"] == state.get("candidate_hash") == stored},
        {"gate": "all_required_checks_ran", "pass": REQUIRED_CHECKS <= ran, "detail": sorted(REQUIRED_CHECKS - ran)},
        {"gate": "inputs_unchanged", "pass": not changed, "detail": changed},
    ]


def publish(state: dict, rt: Runtime) -> dict:
    gates = publish_gates(state, rt)
    ok = all(g["pass"] for g in gates)
    rt.tracer.event("decision", decision_point="publish_gate", publish=ok, gates=gates)
    if not ok:
        raise IntegrityError(f"publish gate refused: {[g for g in gates if not g['pass']]}")
    dec = state["drift"]["decision"]
    rt.store.publish(state["label"], state["month"], state["run_id"], state["attempt"], {
        "run_id": state["run_id"], "model_id": state["model_id"], "attempts": state["attempt"],
        "revenue_definition": rt.contract.revenue.definition, "source_table": state["source_table"],
        "source_version": state["source_version"], "input_hashes": state["hashes"], "gates": gates,
        "checks": state["verdict"]["checks"], "reviewer": state["verdict"].get("reviewer"),
        "adaptations": dec["adaptations"], "warnings": dec["warnings"], "column_map": dec["column_map"]})
    return {"status": "PASS"}


def refuse(state: dict, rt: Runtime) -> dict:
    r = state["refusal"]
    rt.store.refuse(state["label"], state["month"], state["run_id"], r,
                    HUMAN_ACTIONS.get(r["category"], HUMAN_ACTIONS["internal_error"]),
                    {"findings": (state.get("drift") or {}).get("findings"), "verdict": state.get("verdict"),
                     "attempt_history": state.get("attempt_history"), "budget": rt.budget.snapshot()})
    return {"status": "REFUSED"}


# ------------------------------------------------------------------ routing and graph

STEPS = {"ingest": ingest, "profile": profile, "build": build, "verify": verify, "retry_gate": retry_gate,
         "publish": publish, "refuse": refuse}


def next_step(step: str, s: dict) -> str:
    """The whole flow in one place. Used by the graph and saved with every step."""
    if step == "refuse":
        return END
    if s.get("refusal"):
        return "refuse"
    accepted = (s.get("verdict") or {}).get("accept")
    if step == "build":
        return "retry_gate" if s.get("verdict") else "verify"
    if step == "verify":
        return "publish" if accepted else "retry_gate"
    return {"ingest": "profile", "profile": "build", "retry_gate": "build", "publish": END}[step]


def _guard(name: str, rt: Runtime) -> Callable[[dict], dict]:
    def node(state: dict) -> dict:
        rt.tracer.event("step", name=name, attempt=state.get("attempt", 0))
        try:
            if name != "refuse":  # a run that is over budget must still be able to record its refusal
                rt.budget.charge_step()
            update = STEPS[name](state, rt)
        except Exception as e:  # noqa: BLE001 - fail closed on anything unexpected
            if name == "refuse":
                raise           # a refusal that can't be recorded must fail loudly
            category = e.category if isinstance(e, SquadError) else "internal_error"
            reason = str(e) if isinstance(e, SquadError) else f"{type(e).__name__}: {e}"
            rt.tracer.event("error", step=name, category=category, message=reason[:1000])
            update = {"refusal": {"category": category, "reason": reason[:2000], "step": name}}
        update |= {"budget": rt.budget.export(), "seq": state.get("seq", 0) + 1, "counters": dict(rt.tracer.counters)}
        rt.tracer.flush()
        merged = {**state, **update}
        rt.store.save_step(state["run_id"], update["seq"], name, next_step(name, merged), merged)
        if rt.after_step:
            rt.after_step(name)
        return update
    return node


def build_graph(rt: Runtime):
    g = StateGraph(SquadState)
    for name in STEPS:
        g.add_node(name, _guard(name, rt))
        g.add_conditional_edges(name, lambda s, n=name: next_step(n, s), [*STEPS, END])
    g.add_conditional_edges(START, lambda s: s.get("resume_at") or "ingest", [*STEPS, END])
    return g.compile()


def run_squad(store: DeltaStore, month: str, source_table: str, model_id: str = "mock", label: str | None = None,
              fresh: bool = False, baseline: Baseline | None = None, provider: Any = None, writer: Any = None,
              after_step: Callable[[str], None] | None = None, verbose: bool = True) -> dict[str, Any]:
    """Produce the revenue summary for one month, or refuse. Continues a stopped run of the same
    input unless `fresh=True`."""
    label = safe(label or month)
    source_id, _ = store.source_version(source_table)
    run_id = None if fresh else store.find_resumable(label, source_id, model_id)
    saved = store.last_step(run_id) if run_id else None
    if saved is None:
        run_id = f"{label}_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}_{uuid.uuid4().hex[:6]}"
        store.start_run(run_id, month, label, model_id, source_id)

    tracer = Tracer(run_id, store.save_trace, console if verbose else None)
    rt = Runtime(store, model_id, tracer, load_contract(), baseline or load_baseline(BASELINE_PATH), load_limits(),
                 provider, writer, after_step)
    state: dict[str, Any] = {"run_id": run_id, "month": month, "label": label, "model_id": model_id,
                             "source_table": source_table, "seq": 0}
    if saved:
        step, state = saved
        state["resume_at"] = step
        rt.budget.restore(state.get("budget"))
        tracer.restore(state.get("counters"))
        tracer.event("run.resume", next_step=step, attempt=state.get("attempt"))

    started = time.time()
    final = build_graph(rt).invoke(state, {"recursion_limit": rt.limits.run["max_steps"] * 2})
    duration = round(time.time() - started, 1)
    status = final["status"]
    store.finish_run(run_id, status, final.get("attempt") or 0, final.get("refusal"), duration)
    if verbose:
        why = "" if status == "PASS" else f"  reason: {final['refusal']['reason'][:300]}"
        print(f"\n{status}  run={run_id}  attempts={final.get('attempt')}  {duration}s{why}")
    return {"run_id": run_id, "status": status, "label": label, "model_id": model_id, "resumed": bool(saved),
            "attempts": final.get("attempt"), "refusal": final.get("refusal"), "duration_s": duration,
            "drift": final.get("drift"), "checks": (final.get("verdict") or {}).get("checks") or [],
            "history": final.get("attempt_history"), "llm_calls": rt.budget.llm_calls, "tokens": rt.budget.tokens}
