# 合并 EGLL、EGLC、EIDW 三个源机场，单独保留 LFPG，统一各时间尺度的特征和缺失标记。

import os
import sys
from pyspark.sql import SparkSession, Window, functions as F
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Multisource-Dataset"
).config("spark.sql.session.timeZone", "UTC").getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
multi, run = sys.argv[1:]
dst = root + run

paths = {
    "EGLL": root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features",
    "EGLC": root + os.environ.get("ADSB_GEOM_EGLC", "geometry-eglc-all-20261128T182900Z") + "/features",
    "EIDW": root + multi + "/EIDW/features",
    "LFPG": root + multi + "/LFPG/features"
}

keys = ["airport", "trajectory_id"]

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

quality = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["coverage", "max_gap"]
]

def load(airport):
    df = spark.read.parquet(paths[airport]).select(
        *keys, "window_id", "base_lo", "base_hi",
        "hp", *cols, *quality
    )

    complete = F.lit(True)

    for c in cols + quality:
        v = F.col(c).cast("double")
        df = df.withColumn(
            c, F.when(~F.isnan(v) & (F.abs(v) < float("inf")), v)
        )

        if c in cols:
            complete = complete & F.col(c).isNotNull()

    return df.withColumn("complete", complete)

try:
    source = load("EGLL").unionByName(
        load("EGLC")
    ).unionByName(load("EIDW"))

    flights = source.where("airport != 'EGLL'").groupBy(*keys).agg(
        F.max(F.col("hp").cast("int")).alias("has_positive")
    )

    w = Window.partitionBy("airport", "has_positive")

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
        F.when(F.col("rank") <= F.floor(F.col("total") * .70), "train")
        .when(F.col("rank") <= F.floor(F.col("total") * .85), "validation")
        .otherwise("test")
    ).select(*keys, "split")

    old = spark.read.parquet(
        root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
    ).select(*keys, "split")

    split = split.unionByName(old)
    split.write.parquet(dst + "/flight_split")

    split = spark.read.parquet(dst + "/flight_split")

    assert split.groupBy(*keys).count().where("count != 1").count() == 0

    source_count = source.count()
    source.join(split, keys, "inner").write.partitionBy(
        "airport", "split"
    ).parquet(dst + "/source")

    source = spark.read.parquet(dst + "/source")

    stats = source.groupBy("airport", "split").agg(
        F.count("*").alias("windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum(F.col("hp").cast("int")).alias("positive"),
        F.sum(F.col("complete").cast("int")).alias("complete")
    ).orderBy("airport", "split")

    rows = stats.collect()

    if LEGACY: assert sum(r.windows for r in rows) == 505545
    if LEGACY: assert sum(r.positive for r in rows) == 49634
    assert sum(r.windows for r in rows) == source_count
    assert len(rows) == 9
    assert all(r.positive > 0 for r in rows)

    target = load("LFPG")

    target.drop("hp").coalesce(8).write.parquet(
        dst + "/target_features"
    )

    target.select(
        "airport", "window_id", "hp"
    ).coalesce(4).write.parquet(dst + "/target_labels")

    t = spark.read.parquet(dst + "/target_features")

    t_count = t.count()
    if LEGACY: assert t_count == 278605
    assert t.select("window_id").distinct().count() == t_count > 0
    assert not t.where("window_id IS NULL").take(1)

    stats.show(12, truncate=False)

    print("Source airports: 3")
    print("Source windows:", sum(r.windows for r in rows))
    print("Target airport: LFPG")
    print("Target windows:", t.count())
    print("Target labels separated: Yes")
    print("Within-airport flight overlap: 0")

finally:
    spark.stop()
