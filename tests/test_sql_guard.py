"""The guard decides what an agent may run. These tests don't need Spark."""

import pytest

from evals.builder_mutations import MUTATIONS, mutated_writer
from squad.agents.builder import BuilderInput, reference_sql
from squad.contract import load_contract
from squad.errors import GuardrailViolation
from squad.harness.sql_guard import check_sql

BUILDER = {"trips", "zones"}
INP = BuilderInput(month="2024-01", attempt=1, contract_summary="", payment_labels=load_contract().domains.payment_type)


def test_reference_query_is_allowed():
    check_sql(reference_sql(INP), BUILDER)


@pytest.mark.parametrize("mid", list(MUTATIONS))
def test_wrong_builders_reach_the_verifier(mid):
    """The wrong builders must be stopped by the verifier, so the guard has to let them through."""
    check_sql(mutated_writer(mid)(INP)[0], BUILDER)


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM trips",
    "WITH a AS (SELECT * FROM trips), b AS (SELECT * FROM a) SELECT count(*) FROM b",
    "SELECT * FROM trips UNION ALL SELECT * FROM trips",
    "SELECT 'drop table x; secret' AS note FROM zones",
    "SELECT try_divide(1, 2), try_cast(fare_amount AS INT) FROM trips",
])
def test_allowed(sql):
    check_sql(sql, BUILDER)


@pytest.mark.parametrize("sql", [
    "", "not sql at all (", "SELECT 1; SELECT 2",
    "DROP TABLE trips", "DELETE FROM trips", "INSERT INTO trips SELECT * FROM trips",
    "CREATE TABLE x AS SELECT * FROM trips", "SET x = 1", "USE CATALOG main", "DESCRIBE trips", "SHOW TABLES",
    # tables outside the allowlist, or reached by a qualified name or path
    "SELECT * FROM raw_trips", "SELECT * FROM candidate", "SELECT * FROM pipeline_trace",
    "SELECT * FROM main.default.trips", "SELECT * FROM default.trips",
    "SELECT * FROM parquet.`/Volumes/main/x/y.parquet`", "SELECT * FROM system.information_schema.tables",
    "SELECT * FROM trips WHERE fare_amount > (SELECT max(fare) FROM candidate)",
    # a CTE can't be used to disguise a forbidden table
    "WITH candidate AS (SELECT * FROM candidate) SELECT * FROM candidate",
    "WITH a AS (SELECT * FROM b), b AS (SELECT 1 AS x) SELECT * FROM a",
    "SELECT * FROM candidate WHERE 1 IN (WITH candidate AS (SELECT 1 AS x) SELECT x FROM candidate)",
    # table functions and functions that reach outside the query
    "SELECT * FROM read_files('/Volumes/x')", "SELECT * FROM range(10)",
    "SELECT secret('scope', 'key') FROM trips", "SELECT reflect('java.lang.System', 'getenv', 'PATH') FROM trips",
    "SELECT java_method('java.lang.System', 'exit', 0) FROM trips",
    "SELECT ai_query('model', 'prompt') FROM trips", "SELECT http_request(conn => 'x') FROM trips",
    "SELECT main.default.my_udf(1) FROM trips", "SELECT main.default.try_divide(1, 2) FROM trips",
    "SELECT current_user() FROM trips", "SELECT :param FROM trips",
])
def test_blocked(sql):
    with pytest.raises(GuardrailViolation):
        check_sql(sql, BUILDER)


def test_only_the_verifier_sees_the_candidate():
    check_sql("SELECT * FROM candidate", {"trips", "zones", "candidate"})
