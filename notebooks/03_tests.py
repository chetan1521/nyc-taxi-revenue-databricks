# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Test it: changed data and wrong builders
# MAGIC **Part A** changes the real data in known ways and checks that the pipeline publishes or refuses correctly.
# MAGIC `quick` runs three cases (normal data, a renamed column, dollars switching to cents); `all` runs 13.
# MAGIC
# MAGIC **Part B** replaces the builder with ones that make specific mistakes. The verifier must catch every one.
# MAGIC Results are saved to the `eval_results` table.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "nyc_taxi")
dbutils.widgets.text("month", "2024-01")
dbutils.widgets.text("model", "mock")
dbutils.widgets.dropdown("suite", "quick", ["quick", "all"])
catalog, schema, month, model, suite = (dbutils.widgets.get(k).strip() for k in ("catalog", "schema", "month", "model", "suite"))

import os, sys
sys.path.insert(0, os.path.abspath(".."))

from evals.builder_mutations import MUTATIONS
from evals.run_evals import run_mutations, run_scenarios
from evals.scenarios import QUICK, SCENARIOS
from squad.store import DeltaStore

store = DeltaStore(spark, schema, catalog)
source = store.t(store.source_name(month))

# COMMAND ----------

scenarios = run_scenarios(store, month, source, QUICK if suite == "quick" else list(SCENARIOS), model_id=model)

# COMMAND ----------

wrong_builders = run_mutations(store, month, source, ["M1", "M3", "M6"] if suite == "quick" else list(MUTATIONS))

# COMMAND ----------

rows = scenarios + wrong_builders
print(f"{sum(r[6] for r in rows)} of {len(rows)} behaved as expected; wrong numbers published: {sum(r[7] for r in rows)}")
display(spark.table(store.t("eval_results")).orderBy("run_at", ascending=False).limit(len(rows)))
assert all(r[6] for r in rows), "some cases did not behave as expected"
