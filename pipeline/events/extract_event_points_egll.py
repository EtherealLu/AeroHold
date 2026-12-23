# 广播事件区间，按航班关联原始点并裁剪到事件范围，每五秒保留一个代表点。

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Event-Spatiotemporal-Join"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
dst = root + sys.argv[1]

try:
    events = spark.read.option(
        "header", True
    ).csv(dst + "/input/egll_events.csv").select(
        "event_id",
        F.col("flight").alias("trajectory_id"),
        F.col("start_s").cast("long"),
        F.col("end_s_exclusive").cast("long"),
        F.col("duration_s").cast("long")
    )

    events_count = events.count()
    if LEGACY: assert events_count == 14786
    assert events.select("event_id").distinct().count() == events_count > 0
    assert not events.where("event_id IS NULL").take(1)

    assert events.where(
        F.col("start_s").isNull()
        | F.col("end_s_exclusive").isNull()
        | F.col("trajectory_id").isNull()
        | (F.col("end_s_exclusive") <= F.col("start_s"))
    ).count() == 0

    points = spark.read.parquet(
        root + os.environ.get("ADSB_POINTS_RUN", "egll-repacked-20261128T063419Z") + "/prepared/points"
    ).where("airport = 'EGLL'").select(
        "trajectory_id",
        "timestamp",
        "latitude",
        "longitude",
        "altitude",
        "track",
        "groundspeed"
    ).withColumn(
        "point_s", F.col("timestamp").cast("long")
    )

    matched = points.join(
        F.broadcast(events),
        "trajectory_id",
        "inner"
    ).where(
        (F.col("point_s") >= F.col("start_s"))
        & (F.col("point_s") < F.col("end_s_exclusive"))
    )

    sampled = matched.withColumn(
        "sample_bin",
        F.floor(F.col("point_s") / 5).cast("long")
    ).groupBy(
        "event_id", "trajectory_id", "sample_bin"
    ).agg(
        F.min(F.struct(
            "timestamp",
            "point_s",
            "latitude",
            "longitude",
            "altitude",
            "track",
            "groundspeed"
        )).alias("p")
    ).select(
        "event_id",
        "trajectory_id",
        "sample_bin",
        "p.*"
    )

    sampled.coalesce(16).write.parquet(
        dst + "/event_points"
    )

    saved = spark.read.parquet(
        dst + "/event_points"
    )

    observed = saved.groupBy("event_id").agg(
        F.count("*").alias("observed_points"),
        F.min("point_s").alias("first_point_s"),
        F.max("point_s").alias("last_point_s")
    )

    coverage = events.join(
        observed, "event_id", "left"
    ).fillna(
        0, subset=["observed_points"]
    ).withColumn(
        "expected_bins",
        F.floor((F.col("end_s_exclusive")-1)/5)
        - F.floor(F.col("start_s")/5) + 1
    ).withColumn(
        "coverage",
        F.col("observed_points") / F.col("expected_bins")
    )

    coverage.write.parquet(
        dst + "/event_spatial_quality"
    )

    quality = spark.read.parquet(
        dst + "/event_spatial_quality"
    )

    stats = quality.agg(
        F.count("*").alias("events"),
        F.sum("observed_points").alias("sampled_points"),
        F.sum(
            F.when(F.col("observed_points") > 0, 1)
            .otherwise(0)
        ).alias("matched_events"),
        F.sum(
            F.when(F.col("observed_points") == 0, 1)
            .otherwise(0)
        ).alias("empty_events"),
        F.avg("coverage").alias("mean_coverage"),
        F.min("coverage").alias("min_coverage"),
        F.max("coverage").alias("max_coverage")
    ).first()

    for key, value in stats.asDict().items():
        print(f"{key}: {value}")

    assert stats.events == events_count
    assert stats.sampled_points > 0
    assert stats.max_coverage <= 1.000001

    quality.withColumn(
        "quality",
        F.when(F.col("coverage") >= 0.95, "High")
        .when(F.col("coverage") >= 0.80, "Medium")
        .when(F.col("coverage") > 0, "Low")
        .otherwise("Empty")
    ).groupBy("quality").count().show()

    print("EVENT_SPATIAL_JOIN_SUCCESS")

finally:
    spark.stop()
