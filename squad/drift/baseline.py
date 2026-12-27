"""Build and load the baseline: the profile of the month(s) the squad was built against.

The baseline is only ever (re)built by an explicit human command
(calling build_baseline and save_baseline), never by an agent during a run.
"""

from __future__ import annotations

import json
from pathlib import Path

from squad.config import BASELINE_PATH, load_limits
from squad.drift import profile as prof
from squad.drift.models import Baseline, BaselineColumn
from squad.harness.budget import BudgetGovernor
from squad.harness.gateway import SqlGateway
from squad.harness.trace import Tracer
from squad.store import DeltaStore


def build_baseline(store: DeltaStore, tables: dict[str, str]) -> Baseline:
    """`tables`: month -> loaded source table."""
    lim = load_limits()
    cols: dict[str, BaselineColumn] = {}
    rows: list[int] = []
    pay: set[int] = set()
    vend: set[int] = set()
    for month, table in tables.items():
        gw = SqlGateway(store.spark, f"SELECT * FROM {table}", store.t("zones"), Tracer(f"baseline-{month}"),
                        BudgetGovernor(lim.run, lim.sql), lim.sql)
        p = prof.column_stats(gw, month)
        sem = prof.semantic_stats(gw, {c: c for c in p.columns
                                       if c in ("payment_type", "VendorID", "tpep_pickup_datetime",
                                                "fare_amount", "tip_amount", "total_amount")}, {}, month)
        rows.append(p.row_count)
        pay |= {int(float(k)) for k in sem.get("payment_type_counts", {}) if k not in ("None", "nan")}
        vend |= set(sem.get("vendor_ids", []))
        for name, c in p.columns.items():
            b = cols.get(name)
            if b is None:
                cols[name] = BaselineColumn(family=c.family, null_rate_max=c.null_rate, mean_min=c.mean, mean_max=c.mean)
            else:
                b.null_rate_max = max(b.null_rate_max, c.null_rate)
                if c.mean is not None:
                    b.mean_min = c.mean if b.mean_min is None else min(b.mean_min, c.mean)
                    b.mean_max = c.mean if b.mean_max is None else max(b.mean_max, c.mean)
    return Baseline(reference_months=sorted(tables), row_count_mean=sum(rows) / len(rows), columns=cols,
                    payment_types_seen=sorted(pay), vendor_ids_seen=sorted(vend))


def save_baseline(b: Baseline, path: Path = BASELINE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(b.model_dump(mode="json"), indent=2), encoding="utf-8")


def load_baseline(path: Path = BASELINE_PATH) -> Baseline:
    return Baseline.model_validate_json(path.read_text(encoding="utf-8"))
