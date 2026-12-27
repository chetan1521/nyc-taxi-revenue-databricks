"""Delta Lake storage: loading sources, saved steps, candidates, published results.

Agents never touch this module; only the harness does.

Tables (all in <catalog>.<schema>):
    raw_trips__<label>        one source file per batch, loaded as-is
    zones                     taxi zone lookup
    pipeline_steps            state after every step; what a stopped run resumes from
    pipeline_trace            every query, model call, check and decision
    pipeline_runs             one row per run: RUNNING, PASS or REFUSED
    revenue_candidates        the builder's output per attempt, before it is trusted
    revenue_by_zone_payment   published results only
    revenue_evidence          the checks and input versions behind each published result
    refusals                  why a run refused, and what a person should do
"""

from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

from squad.errors import SourceUnavailable, SquadError
from squad.harness.trace import sha256_text

_SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,80}")
# table changes that don't change rows; Databricks runs some of them by itself
_MAINTENANCE = {"OPTIMIZE", "VACUUM START", "VACUUM END", "SET TBLPROPERTIES", "COMPUTE STATS", "ANALYZE TABLE"}

OUTPUT_DDL = ("pickup_zone_id INT, borough STRING, zone STRING, payment_type INT, payment_type_label STRING, "
              "trips BIGINT, fare_revenue DOUBLE, tip_revenue DOUBLE, revenue DOUBLE, gross_billed DOUBLE, "
              "negative_amount_trips BIGINT")
OUTPUT_COLS = [c.split()[0] for c in OUTPUT_DDL.split(", ")]

TABLES = {
    "pipeline_steps": "run_id STRING, seq INT, step STRING, next_step STRING, state_json STRING, recorded_at TIMESTAMP",
    "pipeline_trace": "run_id STRING, seq INT, ts DOUBLE, type STRING, payload STRING",
    "pipeline_runs": "run_id STRING, month STRING, label STRING, model_id STRING, source_id STRING, status STRING, "
                     "attempts INT, refusal_category STRING, refusal_reason STRING, duration_s DOUBLE, "
                     "started_at TIMESTAMP",
    "revenue_candidates": f"run_id STRING, attempt INT, {OUTPUT_DDL}",
    "revenue_by_zone_payment": f"label STRING, month STRING, run_id STRING, {OUTPUT_DDL}",
    "revenue_evidence": "label STRING, month STRING, run_id STRING, evidence_json STRING, published_at TIMESTAMP",
    "refusals": "label STRING, month STRING, run_id STRING, category STRING, step STRING, reason STRING, "
                "human_action STRING, detail_json STRING, refused_at TIMESTAMP",
}


def safe(value: str) -> str:
    """Labels and run ids end up inside SQL predicates, so only plain characters are allowed."""
    if not _SAFE.fullmatch(value or ""):
        raise SquadError(f"invalid label or id: {value!r}")
    return value


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class DeltaStore:
    def __init__(self, spark, schema: str, catalog: str | None = None):
        self.spark = spark
        self.namespace = ".".join(f"`{p}`" for p in (catalog, schema) if p)
        spark.conf.set("spark.sql.session.timeZone", "UTC")

    def t(self, name: str) -> str:
        return f"{self.namespace}.`{name}`"

    def setup(self) -> None:
        self.spark.sql(f"CREATE SCHEMA IF NOT EXISTS {self.namespace}")
        for name, ddl in TABLES.items():
            self.spark.sql(f"CREATE TABLE IF NOT EXISTS {self.t(name)} ({ddl}) USING DELTA")

    # ---- sources ---------------------------------------------------------
    @staticmethod
    def source_name(label: str) -> str:
        return "raw_trips__" + re.sub(r"[^a-z0-9]+", "_", safe(label).lower())

    def load_zones(self, csv_path: str) -> None:
        df = self.spark.read.option("header", True).csv(csv_path)
        (df.selectExpr("CAST(LocationID AS INT) AS location_id", "Borough AS borough", "Zone AS zone", "service_zone")
         .write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(self.t("zones")))

    def load_source(self, label: str, parquet_path: str) -> str:
        """Copy one Parquet file into its own Delta table. Reloading the same file does nothing,
        so the table version (which a resumed run depends on) stays the same."""
        name = self.t(self.source_name(label))
        try:
            m = self.spark.read.parquet(parquet_path).select(
                "_metadata.file_size", "_metadata.file_modification_time").limit(1).collect()[0]
        except Exception as e:  # noqa: BLE001
            raise SourceUnavailable(f"can't read {parquet_path}: {str(e)[:200]}") from e
        fingerprint = sha256_text(f"{parquet_path}|{m[0]}|{m[1]}")[:16]
        if self.spark.catalog.tableExists(name):
            props = {r[0]: r[1] for r in self.spark.sql(f"SHOW TBLPROPERTIES {name}").collect()}
            if props.get("squad.source_fingerprint") == fingerprint:
                return name
        self.save_source(label, self.spark.read.parquet(parquet_path))
        self.spark.sql(f"ALTER TABLE {name} SET TBLPROPERTIES ('squad.source_fingerprint' = '{fingerprint}')")
        return name

    def save_source(self, label: str, df) -> str:
        name = self.t(self.source_name(label))
        df.write.format("delta").mode("overwrite").option("overwriteSchema", True).saveAsTable(name)
        return name

    def source_version(self, table: str) -> tuple[str, int]:
        """(identity, version). The identity changes whenever the rows could have changed."""
        table_id = self.spark.sql(f"DESCRIBE DETAIL {table}").select("id").collect()[0][0]
        hist = self.spark.sql(f"DESCRIBE HISTORY {table}").select("version", "operation").collect()
        newest = max(hist, key=lambda r: r[0])[0]
        data = max((r[0] for r in hist if r[1] not in _MAINTENANCE), default=newest)
        return f"{table_id}@v{data}", int(newest)

    # ---- steps, runs, trace ----------------------------------------------
    def _append(self, table: str, rows: list[tuple]) -> None:
        self.spark.createDataFrame(rows, TABLES[table]).write.format("delta").mode("append").saveAsTable(self.t(table))

    def save_step(self, run_id: str, seq: int, step: str, next_step: str, state: dict[str, Any]) -> None:
        self._append("pipeline_steps", [(run_id, seq, step, next_step, json.dumps(state, default=str), _now())])

    def last_step(self, run_id: str) -> tuple[str, dict[str, Any]] | None:
        r = self.spark.sql(f"SELECT next_step, state_json FROM {self.t('pipeline_steps')} "
                           f"WHERE run_id = '{safe(run_id)}' ORDER BY seq DESC LIMIT 1").collect()
        return (r[0][0], json.loads(r[0][1])) if r else None

    def save_trace(self, rows: list[tuple]) -> None:
        self._append("pipeline_trace", rows)

    def start_run(self, run_id: str, month: str, label: str, model_id: str, source_id: str) -> None:
        self._append("pipeline_runs", [(run_id, month, label, model_id, source_id, "RUNNING", None, None, None, None, _now())])

    def find_resumable(self, label: str, source_id: str, model_id: str) -> str | None:
        """The latest run for this exact input, only if it never finished."""
        r = self.spark.table(self.t("pipeline_runs")).where(
            f"label = '{safe(label)}' AND source_id = '{source_id}'").orderBy("started_at", ascending=False).limit(1).collect()
        return r[0]["run_id"] if r and r[0]["status"] == "RUNNING" and r[0]["model_id"] == model_id else None

    def finish_run(self, run_id: str, status: str, attempts: int, refusal: dict | None, duration_s: float) -> None:
        refusal = refusal or {}
        row = [(safe(run_id), status, attempts, refusal.get("category"), refusal.get("reason"), duration_s)]
        self.spark.createDataFrame(row, "run_id STRING, status STRING, attempts INT, category STRING, reason STRING, "
                                        "duration_s DOUBLE").createOrReplaceTempView("run_update")
        self.spark.sql(f"MERGE INTO {self.t('pipeline_runs')} r USING run_update u ON r.run_id = u.run_id "
                       "WHEN MATCHED THEN UPDATE SET status = u.status, attempts = u.attempts, "
                       "refusal_category = u.category, refusal_reason = u.reason, duration_s = u.duration_s")

    # ---- candidates ------------------------------------------------------
    def _replace(self, table: str, df, predicate: str) -> None:
        """Atomically replace only the rows matching the predicate."""
        df.write.format("delta").mode("overwrite").option("replaceWhere", predicate).saveAsTable(self.t(table))

    def save_candidate(self, df, run_id: str, attempt: int, max_rows: int) -> None:
        casts = [f"CAST(`{c.split()[0]}` AS {c.split()[1]}) AS {c.split()[0]}" for c in OUTPUT_DDL.split(", ")]
        out = df.limit(max_rows + 1).selectExpr(f"'{safe(run_id)}' AS run_id", f"CAST({int(attempt)} AS INT) AS attempt", *casts)
        self._replace("revenue_candidates", out, f"run_id = '{run_id}' AND attempt = {int(attempt)}")

    def candidate(self, run_id: str, attempt: int):
        return (self.spark.table(self.t("revenue_candidates"))
                .where(f"run_id = '{safe(run_id)}' AND attempt = {int(attempt)}").select(*OUTPUT_COLS))

    def candidate_hash(self, run_id: str, attempt: int) -> tuple[str, int]:
        """Hash of the stored rows. Money is rounded to cents first: Spark adds doubles in a
        varying order, so the last digits can differ between two runs of the same query."""
        rows = [tuple(round(v, 2) if isinstance(v, float) else v for v in r)
                for r in self.candidate(run_id, attempt).collect()]
        return sha256_text(json.dumps(sorted(rows, key=repr))), len(rows)

    # ---- results ---------------------------------------------------------
    def publish(self, label: str, month: str, run_id: str, attempt: int, evidence: dict[str, Any]) -> None:
        """Evidence first, results last, so a published row always has its evidence."""
        where = f"label = '{safe(label)}'"
        ev = self.spark.createDataFrame([(label, month, run_id, json.dumps(evidence, default=str), _now())],
                                        TABLES["revenue_evidence"])
        self._replace("revenue_evidence", ev, where)
        self.spark.sql(f"DELETE FROM {self.t('refusals')} WHERE {where}")
        money = {"fare_revenue", "tip_revenue", "revenue", "gross_billed"}
        cols = [f"round({c}, 2) AS {c}" if c in money else c for c in OUTPUT_COLS]
        out = self.candidate(run_id, attempt).selectExpr(f"'{label}' AS label", f"'{safe(month)}' AS month",
                                                         f"'{safe(run_id)}' AS run_id", *cols)
        self._replace("revenue_by_zone_payment", out, where)

    def refuse(self, label: str, month: str, run_id: str, refusal: dict[str, Any], human_action: str,
               detail: dict[str, Any]) -> None:
        """Remove any earlier result first: a stale number must never sit next to a refusal.
        (It stays reachable through Delta time travel.)"""
        where = f"label = '{safe(label)}'"
        for table in ("revenue_by_zone_payment", "revenue_evidence"):
            self.spark.sql(f"DELETE FROM {self.t(table)} WHERE {where}")
        row = self.spark.createDataFrame(
            [(label, month, run_id, refusal["category"], refusal.get("step"), refusal["reason"], human_action,
              json.dumps(detail, default=str), _now())], TABLES["refusals"])
        self._replace("refusals", row, where)
