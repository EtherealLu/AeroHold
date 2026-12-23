import os
# EGLC 的第 7 批提前单独跑过，合并时从对应的运行目录补回，避免重复计算。

from pyspark.sql import SparkSession, functions as F
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Geometry-Merge"
).getOrCreate()

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/")
run = root + "/" + os.environ.get("ADSB_GEOM_EGLC", "geometry-eglc-all-20261128T182900Z")
paths = [f"{run}/batch-{i}/features/airport=EGLC" for i in range(16)]
if "ADSB_GEOM_EGLC" not in os.environ:
    paths[7] = root + "/geometry-eglc-b07-20261128T175908Z/features/airport=EGLC"

try:
    features = spark.read.option(
        "recursiveFileLookup", "true"
    ).parquet(*paths).withColumn("airport", F.lit("EGLC"))

    output = run + "/features"

    features.write.partitionBy("airport").parquet(output)

    saved = spark.read.parquet(output)

    stats = saved.agg(
        F.count("*").alias("windows"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.sum(F.col("hp").cast("int")).alias("positive"),
        F.count("base_closure").alias("valid_closure"),
        F.avg("base_coverage").alias("mean_coverage")
    ).first()

    expected = spark.read.parquet(
        root + "/" + os.environ.get("ADSB_EGLC_POINTS_RUN", "eglc-dual-20261127T124501Z") + "/prepared/windows"
    ).where("airport = 'EGLC'")

    keys = ["airport", "window_id", "trajectory_id", "hp"]

    diff = saved.select(*keys).withColumn(
        "delta", F.lit(1)
    ).unionByName(
        expected.select(*keys).withColumn("delta", F.lit(-1))
    ).groupBy(*keys).agg(
        F.sum("delta").alias("difference")
    ).where("difference != 0").count()

    print(f"Windows: {stats.windows}")
    print(f"Unique windows: {stats.unique_windows}")
    print(f"Positive windows: {stats.positive}")
    print(f"Valid closure: {stats.valid_closure}")
    print(f"Mean coverage: {stats.mean_coverage:.6f}")
    print(f"Alignment differences: {diff}")

    if LEGACY: assert stats.windows == 35180
    assert stats.unique_windows == stats.windows > 0
    if LEGACY: assert stats.positive == 75
    assert diff == 0

    print("GEOMETRY_MERGE_SUCCESS")

finally:
    spark.stop()
