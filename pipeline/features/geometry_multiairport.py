# 对多个机场分批计算同一组几何特征，检查各批的完成状态以支持中断后继续处理。

import sys
import time
from pyspark.sql import SparkSession, functions as F
from geometry_features_batch import extract

airport, prepared, partitioned, output = sys.argv[1:]

spark = SparkSession.builder.appName(
    f"ADSB-Geometry-{airport}"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

def completed(path):
    p = spark._jvm.org.apache.hadoop.fs.Path(path + "/_SUCCESS")
    return p.getFileSystem(
        spark._jsc.hadoopConfiguration()
    ).exists(p)

try:
    points = spark.read.parquet(partitioned + "/points")
    windows = spark.read.parquet(partitioned + "/windows")

    batches = sorted(
        r.batch for r in windows.select("batch").distinct().collect()
    )

    for batch in batches:
        dst = f"{output}/batch={batch}"

        if completed(dst):
            print(airport, batch, "skipped", flush=True)
            continue

        start = time.perf_counter()

        p = points.where(F.col("batch") == batch).drop("batch")
        w = windows.where(F.col("batch") == batch).drop("batch")

        extract(w, p).write.mode("overwrite").partitionBy(
            "airport"
        ).parquet(dst)

        elapsed = time.perf_counter() - start

        print(
            f"{airport} batch {batch+1}/64: {elapsed:.3f} s",
            flush=True
        )

    df = spark.read.parquet(output)

    stats = df.agg(
        F.count("*").alias("windows"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum(F.col("hp").cast("int")).alias("positive"),
        F.count("base_closure").alias("valid_closure"),
        F.avg("base_coverage").alias("coverage")
    ).first()

    keys = [
        "airport", "window_id", "trajectory_id",
        "label_flight_id", "hp"
    ]

    actual = df.select(*keys)
    expected = spark.read.parquet(
        prepared + "/windows"
    ).select(*keys)

    diff = actual.withColumn("delta", F.lit(1)).unionByName(
        expected.withColumn("delta", F.lit(-1))
    ).groupBy(*keys).agg(
        F.sum("delta").alias("delta")
    ).where("delta != 0").count()

    for k, v in stats.asDict().items():
        print(k, v)

    print("Alignment differences:", diff)

    expected_counts = {
        "EIDW": (112445, 3035),
        "LFPG": (278605, 188)
    }

    n, positive = expected_counts[airport]

    assert stats.windows == stats.unique_windows == n
    assert stats.positive == positive
    assert diff == 0

    print(airport, "Feature validation: PASS")

finally:
    spark.stop()
