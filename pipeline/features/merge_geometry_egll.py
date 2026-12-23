import os
# 汇集希思罗的特征批次，为按航班划分训练集、验证集和测试集提供统一输入。

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder \
    .appName("ADSB-EGLL-Geometry-Merge") \
    .config("spark.sql.session.timeZone", "UTC") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
run = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z")
prepared = root + os.environ.get("ADSB_POINTS_RUN", "egll-repacked-20261128T063419Z") + "/prepared"

try:
    paths = [
        f"{run}/batch-{i}/features"
        for i in range(64)
    ]

    features = spark.read.option(
        "recursiveFileLookup", "true"
    ).parquet(
        *[p + "/airport=EGLL" for p in paths]
    ).withColumn("airport", F.lit("EGLL"))

    features.coalesce(8).write.partitionBy(
        "airport"
    ).parquet(run + "/features")

    df = spark.read.parquet(run + "/features")

    stats = df.agg(
        F.count("*").alias("windows"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.sum(F.col("hp").cast("int")).alias("positive"),
        F.count("base_closure").alias("valid_closure"),
        F.avg("base_coverage").alias("coverage")
    ).first()

    keys = [
        "airport",
        "window_id",
        "trajectory_id",
        "label_flight_id",
        "hp"
    ]

    actual = df.select(*keys).withColumn(
        "hp", F.col("hp").cast("int")
    )

    expected = spark.read.parquet(
        prepared + "/windows"
    ).where("airport = 'EGLL'").select(*keys).withColumn(
        "hp", F.col("hp").cast("int")
    )

    differences = actual.withColumn(
        "delta", F.lit(1)
    ).unionByName(
        expected.withColumn("delta", F.lit(-1))
    ).groupBy(*keys).agg(
        F.sum("delta").alias("delta")
    ).where(F.col("delta") != 0).count()

    print("Windows:", stats.windows)
    print("Unique windows:", stats.unique_windows)
    print("Positive windows:", stats.positive)
    print("Valid closure:", stats.valid_closure)
    print("Mean coverage:", round(stats.coverage, 6))
    print("Alignment differences:", differences)

    if LEGACY: assert stats.windows == 357920
    assert stats.unique_windows == stats.windows > 0
    if LEGACY: assert stats.positive == 46524
    assert differences == 0

    print("GEOMETRY_MERGE_SUCCESS")

finally:
    spark.stop()
