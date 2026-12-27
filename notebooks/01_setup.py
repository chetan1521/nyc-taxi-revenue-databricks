# Databricks notebook source
# MAGIC %md
# MAGIC # 1. Setup: load the taxi data into Delta tables
# MAGIC Creates the schema, a volume for the raw files, and the pipeline's tables, then loads one month.
# MAGIC
# MAGIC Free Edition restricts internet access, so the download may be blocked. If it is, the cell tells you
# MAGIC which two files to upload to the volume by hand. Then run it again.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements.txt
# MAGIC %restart_python

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "nyc_taxi")
dbutils.widgets.text("month", "2024-01")
catalog, schema, month = (dbutils.widgets.get(k).strip() for k in ("catalog", "schema", "month"))

import os, sys
sys.path.insert(0, os.path.abspath(".."))

from squad.config import TRIP_URL, ZONE_URL
from squad.store import DeltaStore, safe

safe(month)
store = DeltaStore(spark, schema, catalog)
store.setup()
spark.sql(f"CREATE VOLUME IF NOT EXISTS {store.t('raw_files')}")
volume = f"/Volumes/{catalog}/{schema}/raw_files"
print("Schema and tables are ready. Raw files go in", volume)

# COMMAND ----------

import shutil, urllib.request

def fetch(url: str) -> str:
    path = f"{volume}/{url.rsplit('/', 1)[1]}"
    if os.path.exists(path):
        print("already there:", path)
        return path
    try:
        tmp = "/tmp/" + os.path.basename(path)
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        shutil.copy(tmp, path)
        print("downloaded:", path)
        return path
    except Exception as e:
        raise RuntimeError(
            f"Couldn't download the file from here ({type(e).__name__}). Download it in your own browser from\n  {url}\n"
            f"then upload it to {volume} (Catalog > {catalog} > {schema} > raw_files > Upload to this volume) "
            "and run this cell again.") from None

zones_csv, trips_file = fetch(ZONE_URL), fetch(TRIP_URL.format(month=month))

# COMMAND ----------

store.load_zones(zones_csv)
table = store.load_source(month, trips_file)
print(table, "rows:", spark.table(table).count(), "version:", store.source_version(table)[0])
display(spark.table(table).limit(5))
