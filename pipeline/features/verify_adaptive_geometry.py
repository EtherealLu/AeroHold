import os
# 用 Spark 对照自适应分桶方案和连接基准，核查候选规模与实际计算结果。

import csv
import math
import time
from pathlib import Path
from pyspark.sql import SparkSession, functions as F

from geometry_features_batch import extract as fixed
from geometry_features_adaptive import extract as adaptive
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

p = Path("outputs/eham-infer-20261203T062637Z")

spark = SparkSession.builder.appName(
    "ADSB-Adaptive-Temporal-Join"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

try:
    points = spark.read.option(
        "basePath", (p / "points").resolve().as_uri()
    ).parquet((p / "points").resolve().as_uri()).cache()

    windows = spark.read.parquet(
        (p / "predictions").resolve().as_uri()
    ).select(
        "airport", "trajectory_id", "window_id",
        F.lit(None).cast("string").alias("label_flight_id"),
        F.lit(None).cast("boolean").alias("hp"),
        F.expr("timestamp_seconds(base_lo)").alias("window_start"),
        F.expr("timestamp_seconds(base_hi)").alias("window_stop")
    ).cache()

    with open(p / "temporal_join_benchmark.csv") as f:
        rows = [
            ("EHAM", r["flight"], int(r["bucket_s"]))
            for r in csv.DictReader(f)
            if r["adaptive"] == "True"
        ]

    widths = spark.createDataFrame(
        rows, ["airport", "trajectory_id", "bucket_s"]
    )

    assert len(rows) == 554
    assert len({r[1] for r in rows}) == 554
    if LEGACY: assert points.count() == 281255
    if LEGACY: assert windows.count() == 3532

    def run(df):
        return {
            r.window_id: r.asDict()
            for r in df.collect()
        }

    start = time.perf_counter()
    a = run(fixed(windows, points))
    t1 = time.perf_counter() - start

    start = time.perf_counter()
    b = run(adaptive(windows, points, widths))
    t2 = time.perf_counter() - start

    if LEGACY: assert len(a) == len(b) == 3532
    assert len(a) == len(b) > 0
    assert a.keys() == b.keys()

    checked = 0

    for key in a:
        assert a[key].keys() == b[key].keys()

        for c, x in a[key].items():
            y = b[key][c]

            if isinstance(x, float) and isinstance(y, float):
                equal = (
                    (math.isnan(x) and math.isnan(y))
                    or math.isclose(
                        x, y, rel_tol=1e-9, abs_tol=1e-8
                    )
                )
            else:
                equal = x == y

            assert equal, (key, c, x, y)
            checked += 1

    print("Flights:", len(rows))
    print("Windows:", len(a))
    print("Compared feature values:", checked)
    print("Fixed bucket seconds:", round(t1, 3))
    print("Adaptive bucket seconds:", round(t2, 3))
    print("Feature equivalence: PASS")
    print("ADAPTIVE_SPARK_VALIDATION_SUCCESS")

finally:
    spark.stop()
