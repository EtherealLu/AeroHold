# EGLC 的第 7 批提前单独跑过，合并时从对应的运行目录补回，避免重复计算。

from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName(
    "ADSB-Geometry-Merge"
).getOrCreate()

root = "hdfs:///user/hadoop/adsb/runs"
run = root + "/geometry-eglc-all-20261128T182900Z"

paths = [
    f"{run}/batch-{i}/features/airport=EGLC"
    for i in range(16) if i != 7
]

paths.append(
    root + "/geometry-eglc-b07-20261128T175908Z/features/airport=EGLC"
)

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
        root + "/eglc-dual-20261127T124501Z/prepared/windows"
    )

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

    assert stats.windows == 35180
    assert stats.unique_windows == 35180
    assert stats.positive == 75
    assert diff == 0

    print("GEOMETRY_MERGE_SUCCESS")

finally:
    spark.stop()
