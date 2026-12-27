"""End-to-end tests on local Spark and Delta, with the offline mock model."""

import json

import pytest

from evals.builder_mutations import MUTATIONS
from evals.run_evals import run_mutations, run_scenarios
from evals.scenarios import SCENARIOS
from squad.agents.builder import reference_sql
from squad.errors import SquadError
from squad.llm.providers import MockProvider
from squad.llm.roles import MOCK_RESPONDERS
from squad.orchestrator import REQUIRED_CHECKS, run_squad
from squad.store import safe
from tests.conftest import MONTH


def published(store, label):
    return store.spark.table(store.t("revenue_by_zone_payment")).where(f"label = '{label}'")


def go(store, trips, baseline, label, **kw):
    return run_squad(store, MONTH, trips, label=label, baseline=baseline, verbose=False, **{"fresh": True, **kw})


def test_published_numbers_match_the_source(store, trips, baseline):
    r = go(store, trips, baseline, "ok")
    assert r["status"] == "PASS" and r["attempts"] == 1
    assert {c["name"] for c in r["checks"] if c["passed"]} >= REQUIRED_CHECKS
    got = published(store, "ok").selectExpr("sum(revenue)", "sum(trips)", "count(*)", "count(DISTINCT pickup_zone_id, payment_type)").collect()[0]
    want = store.spark.sql(f"SELECT sum(fare_amount + tip_amount), count(*) FROM {trips} "
                           "WHERE tpep_pickup_datetime >= '2024-01-01' AND tpep_pickup_datetime < '2024-02-01'").collect()[0]
    assert abs(got[0] - want[0]) < 0.05 and got[1] == want[1] == 19980 and got[2] == got[3]
    ev = json.loads(store.spark.table(store.t("revenue_evidence")).where("label = 'ok'").collect()[0]["evidence_json"])
    assert all(g["pass"] for g in ev["gates"]) and ev["run_id"] == r["run_id"]


@pytest.mark.parametrize("sid", list(SCENARIOS))
def test_scenario(store, trips, baseline, sid):
    row = run_scenarios(store, MONTH, trips, [sid], baseline=baseline)[0]
    assert row[6], row


@pytest.mark.parametrize("mid", list(MUTATIONS))
def test_wrong_builder_never_publishes(store, trips, baseline, mid):
    row = run_mutations(store, MONTH, trips, [mid], baseline=baseline)[0]
    assert row[6], row
    assert published(store, f"{MONTH}__{mid}").count() == 0


def test_builder_repairs_after_feedback(store, trips, baseline):
    seen = []

    def writer(inp):
        seen.append(inp)
        sql = reference_sql(inp)
        return (sql if inp.attempt > 1 else sql.replace("sum(t.fare_amount + t.tip_amount)", "sum(t.fare_amount)")), {}

    r = go(store, trips, baseline, "repair", writer=writer)
    assert r["status"] == "PASS" and r["attempts"] == 2
    text = " ".join(seen[1].feedback)
    assert "revenue_total" in text and not any(ch.isdigit() for ch in text)  # never the verifier's numbers


def test_forbidden_query_is_blocked_and_refused(store, trips, baseline):
    r = go(store, trips, baseline, "forbidden", writer=lambda inp: (f"SELECT {inp.attempt} AS x FROM raw_trips", {}))
    assert r["status"] == "REFUSED" and r["attempts"] == 3 and r["refusal"]["category"] == "repair_exhausted"


def test_refusal_removes_an_earlier_result(store, trips, baseline):
    assert go(store, trips, baseline, "stale")["status"] == "PASS"
    bad = store.save_source("stale_src", SCENARIOS["D6"].change(store.spark.table(trips)))
    assert go(store, bad, baseline, "stale")["status"] == "REFUSED"
    assert published(store, "stale").count() == 0
    assert store.spark.table(store.t("refusals")).where("label = 'stale'").count() == 1


class Stopped(BaseException):
    """Stands in for a killed job: not an Exception, so the harness can't turn it into a refusal."""


@pytest.mark.parametrize("stop_after", ["profile", "build", "verify"])
def test_stopped_run_continues_from_the_saved_step(store, trips, baseline, stop_after):
    def stop(step):
        if step == stop_after:
            raise Stopped

    label = f"stop_{stop_after}"
    with pytest.raises(Stopped):
        go(store, trips, baseline, label, after_step=stop)
    assert published(store, label).count() == 0
    r = go(store, trips, baseline, label, fresh=False)
    steps = [x["step"] for x in store.spark.table(store.t("pipeline_steps")).where(f"run_id = '{r['run_id']}'").orderBy("seq").collect()]
    assert r["status"] == "PASS" and r["resumed"]
    assert steps == ["ingest", "profile", "build", "verify", "publish"]  # nothing ran twice


def test_source_changed_during_the_run_is_refused(store, trips, baseline):
    table = store.save_source("moving", store.spark.table(trips))

    def change(step):
        if step == "verify":
            store.spark.sql(f"DELETE FROM {table} WHERE PULocationID = 5")

    r = go(store, table, baseline, "moving", after_step=change)
    assert r["status"] == "REFUSED" and r["refusal"]["category"] == "integrity_error"


def test_stored_output_changed_after_verification_is_refused(store, trips, baseline):
    def tamper(step):
        if step == "verify":
            store.spark.sql(f"UPDATE {store.t('revenue_candidates')} SET revenue = revenue + 1 WHERE run_id LIKE 'tamper%'")

    r = go(store, trips, baseline, "tamper", after_step=tamper)
    assert r["status"] == "REFUSED" and "verdict_is_for_this_output" in r["refusal"]["reason"]


@pytest.mark.parametrize("purpose,reply,category", [
    ("write_sql", "sorry, I can't", "invalid_model_output"),
    ("output_review", '{"verdict": "REJECT", "concerns": ["looks odd"]}', "review_rejected"),
])
def test_bad_model_replies_end_in_a_refusal(store, trips, baseline, purpose, reply, category):
    provider = MockProvider({**MOCK_RESPONDERS, purpose: lambda *_: reply})
    r = go(store, trips, baseline, f"model_{purpose}", provider=provider)
    assert r["status"] == "REFUSED" and r["refusal"]["category"] == category


def test_labels_cannot_carry_sql():
    with pytest.raises(SquadError):
        safe("x' OR '1'='1")
