# Databricks notebook source
# MAGIC %md
# MAGIC # 2. Run the agents for one month
# MAGIC `model` is the name of a chat model serving endpoint in your workspace (see **Serving** in the sidebar).
# MAGIC The value `mock` runs the whole pipeline without a model: useful as a first check, but it says nothing about
# MAGIC how a real model behaves.
# MAGIC
# MAGIC If a run is stopped partway, run this notebook again with the same inputs and it continues from the last saved step.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "nyc_taxi")
dbutils.widgets.text("month", "2024-01")
dbutils.widgets.text("model", "mock")
catalog, schema, month, model = (dbutils.widgets.get(k).strip() for k in ("catalog", "schema", "month", "model"))

import os, sys
sys.path.insert(0, os.path.abspath(".."))

from squad.orchestrator import run_squad
from squad.store import DeltaStore

store = DeltaStore(spark, schema, catalog)
result = run_squad(store, month, store.t(store.source_name(month)), model_id=model)

# COMMAND ----------

if result["status"] != "PASS":
    display(spark.table(store.t("refusals")).where(f"label = '{month}'"))
    # fail the job so nobody mistakes a refusal for a finished report
    raise RuntimeError(f"Refused to publish: {result['refusal']['reason']}")

# COMMAND ----------

display(spark.sql(f"""
    SELECT payment_type_label, sum(trips) AS trips, round(sum(revenue), 2) AS revenue
    FROM {store.t('revenue_by_zone_payment')} WHERE label = '{month}' GROUP BY ALL ORDER BY revenue DESC"""))

# COMMAND ----------

# MAGIC %md What each agent did, step by step:

# COMMAND ----------

display(spark.sql(f"""
    SELECT seq, type, payload:agent::string AS agent, payload:purpose::string AS purpose, payload:status::string AS status,
           payload:name::string AS name, payload:passed::string AS passed
    FROM {store.t('pipeline_trace')} WHERE run_id = '{result['run_id']}' ORDER BY seq"""))
