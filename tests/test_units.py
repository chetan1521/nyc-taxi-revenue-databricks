"""Checks that need neither Spark nor a model."""

import pytest

from squad.contract import load_contract
from squad.drift.baseline import load_baseline
from squad.drift.models import Action, ColumnProfile, Finding, Proposal, SourceProfile
from squad.errors import ModelCallFailed
from squad.harness.policy import decide
from squad.harness.trace import redact
from squad.harness.validate import output_schema_errors
from squad.llm.client import extract_json
from squad.llm.providers import DatabricksProvider

C, B = load_contract(), load_baseline()


class FakeClient:
    """Stands in for the Databricks SDK and records what would be sent."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []
        self.api_client = self

    def do(self, method, path, body=None):
        self.sent.append((method, path, dict(body)))
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def reply(content):
    return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}


def test_databricks_provider_calls_the_endpoint():
    fake = FakeClient(reply("hello"))
    r = DatabricksProvider(fake).complete("my-endpoint", "sys", "user", 100, 0.0)
    assert (r.text, r.tokens_in, r.tokens_out) == ("hello", 7, 3)
    assert fake.sent[0][:2] == ("POST", "/serving-endpoints/my-endpoint/invocations")


def test_databricks_provider_reads_reasoning_style_replies():
    parts = [{"type": "reasoning", "summary": []}, {"type": "text", "text": "answer"}]
    assert DatabricksProvider(FakeClient(reply(parts))).complete("m", "s", "u", 10, 0.0).text == "answer"


def test_databricks_provider_retries_without_temperature_when_unsupported():
    fake = FakeClient(ValueError("temperature is not supported for this model"), reply("ok"))
    assert DatabricksProvider(fake).complete("m", "s", "u", 10, 0.0).text == "ok"
    assert "temperature" not in fake.sent[1][2]


def test_databricks_provider_failure_is_reported():
    with pytest.raises(ModelCallFailed):
        DatabricksProvider(FakeClient(RuntimeError("endpoint not found"))).complete("m", "s", "u", 10, 0.0)


def rename_case(mean):
    col = ColumnProfile(name="fare_amt", type="double", family="numeric", null_rate=0.0, mean=mean)
    f = Finding(id="F1", kind="schema_missing", column="fare_amount", detail="", rule_action=Action.NEEDS_REVIEW, candidates=["fare_amt"])
    p = Proposal(finding_id="F1", action=Action.ADAPT, mapping_to="fare_amt")
    return decide([f], [p], SourceProfile(month="2024-01", row_count=1, columns={"fare_amt": col}), B, C, {}, {})


def test_model_can_propose_a_rename_but_the_numbers_decide():
    normal = B.columns["fare_amount"].mean_mid
    assert rename_case(normal).proceed
    assert not rename_case(normal * 100).proceed  # same name, but cents


def test_unrelated_column_with_a_similar_average_is_not_a_rename():
    tip = B.columns["tip_amount"].mean_mid
    col = ColumnProfile(name="tolls_v2", type="double", family="numeric", null_rate=0.0, mean=tip)
    f = Finding(id="F1", kind="schema_missing", column="tip_amount", detail="", rule_action=Action.NEEDS_REVIEW, candidates=["tolls_v2"])
    p = Proposal(finding_id="F1", action=Action.ADAPT, mapping_to="tolls_v2")
    assert not decide([f], [p], SourceProfile(month="2024-01", row_count=1, columns={"tolls_v2": col}), B, C, {}, {}).proceed


def test_model_cannot_loosen_a_stop():
    f = Finding(id="F1", kind="stats", column="fare_amount", detail="cents", rule_action=Action.STOP)
    p = Proposal(finding_id="F1", action=Action.INFO)
    d = decide([f], [p], SourceProfile(month="2024-01", row_count=1, columns={}), B, C, {}, {})
    assert not d.proceed and d.decisions[0].overridden


def test_output_schema_is_checked_by_spark_type():
    good = [(c, {"integer": "bigint", "numeric": "double", "text": "string"}[f]) for c, f in C.output.columns.items()]
    assert output_schema_errors(good, C) == []
    assert output_schema_errors(good[1:], C) and output_schema_errors([*good, ("extra", "int")], C)
    assert output_schema_errors([(c, "string") for c, _ in good], C)


def test_json_is_found_inside_model_prose():
    assert extract_json('Sure!\n```json\n{"sql": "SELECT\n1"}\n```')["sql"] == "SELECT\n1"


def test_tokens_never_reach_the_trace():
    assert "dapi" not in redact("token dapi" + "a" * 32)
