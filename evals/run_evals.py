"""Run the scenarios and the deliberately wrong builders, and record what happened."""

from __future__ import annotations

from typing import Any

from evals.builder_mutations import MUTATIONS, mutated_writer
from evals.scenarios import QUICK, SCENARIOS
from squad.orchestrator import run_squad
from squad.store import DeltaStore

RESULT_DDL = ("suite STRING, case_id STRING, title STRING, model_id STRING, expected STRING, actual STRING, "
              "correct BOOLEAN, wrong_number_published BOOLEAN, detail STRING, duration_s DOUBLE, run_id STRING")


def _final_actions(result: dict[str, Any]) -> dict[str, str]:
    drift = result.get("drift") or {}
    final = {d["finding_id"]: d["final_action"] for d in (drift.get("decision") or {}).get("decisions", [])}
    return {f"{f['kind']}:{f['column']}": final[f["id"]] for f in drift.get("findings", []) if f["id"] in final}


def run_scenarios(store: DeltaStore, month: str, source_table: str, ids: list[str] | None = None,
                  model_id: str = "mock", baseline=None, verbose: bool = False) -> list[tuple]:
    """A scenario is correct only when the final status AND the reason for it are the expected ones."""
    src, out, totals = store.spark.table(source_table), [], {}
    for sid in ids or QUICK:
        s = SCENARIOS[sid]
        label = f"{month}__{sid}"
        table = store.save_source(label, s.change(src))
        r = run_squad(store, month, table, model_id, label=label, fresh=True, baseline=baseline, verbose=verbose)
        actions = _final_actions(r)
        reasons_ok = all(actions.get(k) == v for k, v in s.expected_actions.items())
        published = store.spark.table(store.t("revenue_by_zone_payment")).where(f"label = '{label}'") \
            .selectExpr("sum(revenue) AS r", "sum(trips) AS n").collect()[0]
        if sid == "D0":
            totals = {"r": published["r"], "n": published["n"]}
        # every scenario that may publish keeps the same true revenue as the unchanged month
        wrong = published["n"] is not None and (s.expected_status == "REFUSED" or bool(totals) and (
            abs(published["r"] - (totals["r"] or 0)) > 0.05 or published["n"] != totals["n"]))
        ok = r["status"] == s.expected_status and reasons_ok and not wrong
        detail = (r["refusal"] or {}).get("reason") or f"revenue {published['r']:.2f}, trips {published['n']}"
        out.append(("scenario", sid, s.title, model_id, s.expected_status, r["status"], ok, wrong, detail[:500],
                    r["duration_s"], r["run_id"]))
        print(f"{'ok  ' if ok else 'FAIL'} {sid:<4}{s.title}: {r['status']} ({r['duration_s']}s)")
    _save(store, out)
    return out


def run_mutations(store: DeltaStore, month: str, source_table: str, ids: list[str] | None = None, baseline=None) -> list[tuple]:
    """Replace the builder with one that makes a specific mistake. The verifier must catch it."""
    out = []
    for mid in ids or list(MUTATIONS):
        m = MUTATIONS[mid]
        r = run_squad(store, month, source_table, "mock", label=f"{month}__{mid}", fresh=True, baseline=baseline,
                      writer=mutated_writer(mid), verbose=False)
        failed = {c["name"] for c in r["checks"] if not c["passed"]}
        for h in r["history"] or []:
            failed |= set(h["failed"])
        ok = r["status"] == "REFUSED" and bool(failed & set(m.should_fail))
        out.append(("wrong_builder", mid, m.title, "mock", "REFUSED", r["status"], ok, r["status"] == "PASS",
                    f"failed checks: {sorted(failed)}", r["duration_s"], r["run_id"]))
        print(f"{'ok  ' if ok else 'FAIL'} {mid:<4}{m.title}: {r['status']} {sorted(failed)}")
    _save(store, out)
    return out


def _save(store: DeltaStore, rows: list[tuple]) -> None:
    df = store.spark.createDataFrame(rows, RESULT_DDL).selectExpr("*", "current_timestamp() AS run_at")
    df.write.format("delta").mode("append").saveAsTable(store.t("eval_results"))
