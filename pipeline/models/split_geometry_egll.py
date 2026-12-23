# 按航班是否含阳性窗口分层，再按 70%、15%、15% 划分，防止重叠窗口跨集合泄漏。

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Flight-Stratified-Split"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
dst = root + sys.argv[1] + "/flight_split"

keys = ["airport", "trajectory_id"]

try:
    df = spark.read.parquet(src)

    flights = df.groupBy(*keys).agg(
        F.max(F.col("hp").cast("int")).alias("has_positive")
    )

    # 同航班各窗口共享观测点。先在航班层按是否出现过等待分层，最后再回连窗口。
    w = Window.partitionBy("airport", "has_positive")

    # 使用固定哈希排序，哈希碰撞时用航班编号决定顺序，避免分区数改变划分结果。
    order = w.orderBy(
        F.xxhash64("trajectory_id", F.lit(42)),
        F.col("trajectory_id")
    )

    split = flights.withColumn(
        "rank", F.row_number().over(order)
    ).withColumn(
        "total", F.count("*").over(w)
    ).withColumn(
        "split",
        F.when(F.col("rank") <= F.floor(F.col("total") * 0.7), "train")
        .when(F.col("rank") <= F.floor(F.col("total") * 0.85), "validation")
        .otherwise("test")
    ).select(*keys, "has_positive", "split")

    split.write.parquet(dst)

    saved = spark.read.parquet(dst)

    overlap = saved.groupBy(*keys).count().where(
        F.col("count") != 1
    ).count()

    joined = df.join(saved, keys, "inner")

    stats = joined.groupBy("split").agg(
        F.count("*").alias("windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum(F.col("hp").cast("int")).alias("positive_windows"),
        F.countDistinct(
            F.when(F.col("hp").cast("int") == 1, F.col("trajectory_id"))
        ).alias("positive_flights")
    )

    rows = stats.collect()

    stats.orderBy("split").show(truncate=False)

    if LEGACY: assert sum(r.windows for r in rows) == 357920
    if LEGACY: assert sum(r.positive_windows for r in rows) == 46524
    if LEGACY: assert sum(r.flights for r in rows) == 38550
    assert len(rows) == 3
    assert all(r.positive_windows > 0 for r in rows)
    assert overlap == 0

    print("Flight overlap:", overlap)
    print("FLIGHT_SPLIT_SUCCESS")

finally:
    spark.stop()
