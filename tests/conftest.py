"""A local Spark session in Connect mode, which is how Databricks serverless compute runs code,
plus a small synthetic month of trips so the pipeline tests need no download."""

import os
import tempfile

import pytest

from squad.drift.baseline import build_baseline
from squad.store import DeltaStore

MONTH = "2024-01"


@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession

    b = SparkSession.builder.config("spark.sql.warehouse.dir", "file:///" + tempfile.mkdtemp().replace("\\", "/").lstrip("/"))
    if not os.environ.get("SPARK_CONF_DIR"):  # a machine with its own Spark settings brings its own Delta jars
        b = (b.config("spark.jars.packages", "io.delta:delta-spark_2.13:4.0.0")
             .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
             .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog")
             .config("spark.sql.shuffle.partitions", "4").config("spark.ui.enabled", "false")
             .config("spark.sql.artifact.isolation.enabled", "false"))
    s = b.remote("local[4]").getOrCreate()
    yield s
    s.stop()


@pytest.fixture(scope="session")
def store(spark, tmp_path_factory):
    st = DeltaStore(spark, "taxi_test")
    st.setup()
    csv = tmp_path_factory.mktemp("zones") / "zones.csv"
    csv.write_text("LocationID,Borough,Zone,service_zone\n" + "".join(
        f"{i},Borough {i % 4},Zone {i},Boro Zone\n" for i in [*range(1, 61), 264, 265]))
    st.load_zones(csv.as_posix())
    return st


@pytest.fixture(scope="session")
def trips(spark, store):
    """20,000 trips with negative fares, unknown zones and a few rows from another month."""
    df = spark.sql(f"""
        SELECT CAST(1 + (id DIV 60) % 2 AS INT) AS VendorID,
               CAST(CASE WHEN id < 20 THEN TIMESTAMP'2023-12-31 23:00:00'
                         ELSE TIMESTAMP'{MONTH}-01 00:00:00' + make_dt_interval(0, 0, 0, id * 130) END AS TIMESTAMP_NTZ)
                 AS tpep_pickup_datetime,
               CAST(CASE WHEN id % 100 = 0 THEN 264 ELSE 1 + (id * 7) % 60 END AS INT) AS PULocationID,
               CAST(CASE WHEN id % 10 < 7 THEN 1 WHEN id % 10 < 9 THEN 2 ELSE id % 5 END AS BIGINT) AS payment_type,
               CASE WHEN id % 200 = 7 THEN -8.5D ELSE 10D + (id * 13) % 1700 / 100D END AS fare_amount,
               CASE WHEN id % 10 < 7 THEN 2D + (id * 11) % 350 / 100D ELSE 0D END AS tip_amount,
               CASE WHEN id % 200 = 7 THEN -8.5D ELSE 22D + (id * 13) % 1700 / 100D END AS total_amount,
               CAST(id % 7 AS DOUBLE) AS tolls_amount
        FROM range(20000)""")
    return store.save_source(MONTH, df)


@pytest.fixture(scope="session")
def baseline(store, trips):
    return build_baseline(store, {MONTH: trips})
