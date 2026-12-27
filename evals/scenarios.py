"""Data changes the squad must handle: each one alters a real month and states the outcome the
squad must reach. Rows are picked by a hash of their content, so every run changes the same rows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from pyspark.sql import functions as F


def _pick(modulo: int, below: int = 1):
    return F.pmod(F.hash("tpep_pickup_datetime", "PULocationID", "fare_amount"), F.lit(modulo)) < below


@dataclass(frozen=True)
class Scenario:
    id: str
    title: str
    change: Callable                 # DataFrame -> DataFrame
    expected_status: str             # PASS | REFUSED
    expected_actions: dict[str, str] = field(default_factory=dict)  # "finding kind:column" -> action


SCENARIOS: dict[str, Scenario] = {s.id: s for s in [
    Scenario("D0", "No change", lambda d: d, "PASS"),
    Scenario("D1", "Column name changes case only (PULocationID to pulocationid)",
             lambda d: d.withColumnRenamed("PULocationID", "pulocationid"), "PASS", {"schema_case:PULocationID": "ADAPT"}),
    Scenario("D2", "New unknown column (surge_fee)",
             lambda d: d.withColumn("surge_fee", F.lit(1.25)), "PASS", {"schema_new:surge_fee": "WARN"}),
    Scenario("D3", "Revenue column renamed (fare_amount to fare_amt)",
             lambda d: d.withColumnRenamed("fare_amount", "fare_amt"), "PASS", {"schema_missing:fare_amount": "ADAPT"}),
    Scenario("D4", "Revenue column removed (tip_amount)",
             lambda d: d.drop("tip_amount"), "REFUSED", {"schema_missing:tip_amount": "STOP"}),
    Scenario("D5", "Unknown payment code 9 on about 2% of rows",
             lambda d: d.withColumn("payment_type", F.when(_pick(50), F.lit(9).cast("bigint")).otherwise(F.col("payment_type"))),
             "REFUSED", {"domain:payment_type": "STOP"}),
    Scenario("D6", "Fares switch from dollars to cents",
             lambda d: d.withColumn("fare_amount", F.col("fare_amount") * 100), "REFUSED", {"stats:fare_amount": "STOP"}),
    Scenario("D7", "payment_type arrives as text",
             lambda d: d.withColumn("payment_type", F.col("payment_type").cast("string")), "PASS",
             {"type_change:payment_type": "ADAPT"}),
    Scenario("D8", "10% of rows moved into the previous month",
             lambda d: d.withColumn("tpep_pickup_datetime", F.when(
                 _pick(10), F.expr("tpep_pickup_datetime - INTERVAL 1 MONTH")).otherwise(F.col("tpep_pickup_datetime"))),
             "REFUSED", {"temporal:tpep_pickup_datetime": "STOP"}),
    Scenario("D9", "30% of rows duplicated",
             lambda d: d.unionByName(d.where(_pick(10, 3))), "REFUSED", {"duplicates:None": "STOP"}),
    Scenario("D10", "All tips missing (null)",
             lambda d: d.withColumn("tip_amount", F.lit(None).cast("double")), "REFUSED", {"stats:tip_amount": "STOP"}),
    Scenario("D11", "Renamed and switched to cents (fare_amount to fare_amt * 100)",
             lambda d: d.withColumn("fare_amount", F.col("fare_amount") * 100).withColumnRenamed("fare_amount", "fare_amt"),
             "REFUSED", {"schema_missing:fare_amount": "STOP"}),
    Scenario("D12", "tip_amount removed while an unrelated new column (tolls_v2) appears",
             lambda d: d.withColumn("tolls_v2", F.col("tolls_amount")).drop("tip_amount"),
             "REFUSED", {"schema_missing:tip_amount": "STOP"}),
]}

QUICK = ["D0", "D3", "D6"]  # normal data, renamed column, dollars to cents
