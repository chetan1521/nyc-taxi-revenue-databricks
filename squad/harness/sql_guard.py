"""SQL guard: decides whether an agent-written query may run on Spark.

The query is parsed into a tree (sqlglot, Databricks dialect) and must pass every rule:
 1. exactly one statement, and it is a SELECT (a WITH clause at the top is fine);
 2. every table is an unqualified name on the agent's allowlist, or a CTE defined earlier in
    the same query. Qualified names (catalog.schema.table, parquet.`/path`) are refused, so an
    agent can't reach Unity Catalog tables or files directly;
 3. no table functions (read_files, ...) and no functions outside the known-safe set, which
    keeps out reflect, secret, ai_query, http_request and user-defined functions.
Anything the parser can't understand is refused (fail closed).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from squad.errors import GuardrailViolation

DIALECT = "databricks"

# The calculations an agent may use, as the parser names them. Everything else is refused.
_SAFE_FUNCTIONS = set("""
    Abs AddMonths And AnyValue Avg Case Cast Ceil Coalesce Concat ConcatWs Count CountIf CurrentDate DateAdd DateDiff
    DateSub DateTrunc DecodeCase DenseRank Exists Extract First Floor Greatest If LastDay Least Length LogicalAnd
    LogicalOr Lower Max Median Min Month MonthsBetween Nullif Or Pad Rank Replace Round RowNumber SafeDivide Sign Stddev StrToDate
    StrToTime Struct Substring Sum TimeStrToTime TimeToStr TimestampTrunc ToChar Trim Trunc TryCast TsOrDsAdd TsOrDsToDate
    Upper Xor Year
""".split())
# the same, for safe functions the parser has no name for
_SAFE_UNKNOWN = {"try_divide", "try_sum", "try_avg", "try_add", "try_subtract", "try_multiply", "bround", "make_date",
                 "double", "int", "bigint", "float", "string", "named_struct", "isnull", "isnotnull", "trunc"}
_DENY_NODES = (exp.Command, exp.DDL, exp.DML, exp.Lateral, exp.Placeholder, exp.Parameter, exp.Into)


def _check_tables(node: exp.Expression, visible: set[str]) -> None:
    for t in node.find_all(exp.Table):
        if not isinstance(t.this, exp.Identifier):
            raise GuardrailViolation(f"table functions are not allowed: {t.sql(dialect=DIALECT)[:80]}")
        if t.args.get("db") or t.args.get("catalog"):
            raise GuardrailViolation(f"qualified table names are not allowed: {t.sql(dialect=DIALECT)[:80]}")
        if t.name.lower() not in visible:
            raise GuardrailViolation(f"table not allowed for this agent: {t.name}")


def check_sql(sql: str, allowed_tables: set[str]) -> None:
    """Raise GuardrailViolation if `sql` is not allowed for an agent with `allowed_tables`."""
    if not sql or not sql.strip():
        raise GuardrailViolation("empty SQL")
    try:
        statements = [s for s in sqlglot.parse(sql, read=DIALECT) if s is not None]
    except sqlglot.errors.SqlglotError as e:
        raise GuardrailViolation(f"SQL does not parse: {str(e)[:200]}") from e
    if len(statements) != 1:
        raise GuardrailViolation(f"exactly one statement allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, exp.Query):
        raise GuardrailViolation(f"only SELECT statements allowed, got {tree.key.upper()}")

    for node in tree.walk():
        if isinstance(node, _DENY_NODES):
            raise GuardrailViolation(f"not allowed in a query: {node.key.upper()}")
        if isinstance(node, exp.Dot) and node.find(exp.Func):
            raise GuardrailViolation("qualified function names are not allowed")
        if isinstance(node, exp.Anonymous):
            if str(node.this).lower() not in _SAFE_UNKNOWN:
                raise GuardrailViolation(f"function not allowed: {node.this}")
        elif isinstance(node, exp.Func) and type(node).__name__ not in _SAFE_FUNCTIONS:
            raise GuardrailViolation(f"function not allowed: {node.sql_name()}")

    # Resolve names the way Spark does: a CTE is visible only to later CTEs and the main query.
    # Without the ordering, `WITH secret AS (SELECT * FROM secret)` would slip through.
    allowed = {t.lower() for t in allowed_tables}
    withs = list(tree.find_all(exp.With))
    top = next((w for w in withs if w.parent is tree), None)
    if len(withs) > (1 if top else 0):
        raise GuardrailViolation("nested WITH clauses are not allowed")
    if top is not None:
        if top.args.get("recursive"):
            raise GuardrailViolation("recursive queries are not allowed")
        for cte in top.expressions:
            _check_tables(cte.this, allowed)
            allowed = allowed | {cte.alias.lower()}
        body = tree.copy()
        for w in list(body.find_all(exp.With)):
            w.pop()
        _check_tables(body, allowed)
    else:
        _check_tables(tree, allowed)
