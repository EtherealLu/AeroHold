# 将坐标映射到两公里网格，按采样桶与等待事件的交集累计驻留秒数。

import os
import sys
import math
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Spatiotemporal-Hotspot-Mining"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + sys.argv[1]
dst = root + sys.argv[2]

lat0 = 51.5
lon0 = -0.5
grid = 2000.0
radius = 6371000.0

kx = radius * math.pi / 180 * math.cos(math.radians(lat0))
ky = radius * math.pi / 180

try:
    points = spark.read.parquet(src + "/event_points")

    events = spark.read.parquet(
        src + "/event_spatial_quality"
    ).select(
        "event_id", "start_s", "end_s_exclusive"
    )

    df = points.join(
        F.broadcast(events), "event_id", "inner"
    ).where(
        F.col("latitude").between(-90, 90)
        & F.col("longitude").between(-180, 180)
    )

    # 先做局部平面投影。边界采样桶只计与事件区间重叠的秒数，防止两端各多计一个桶。
    df = df.withColumn(
        "x_m", (F.col("longitude") - lon0) * kx
    ).withColumn(
        "y_m", (F.col("latitude") - lat0) * ky
    ).withColumn(
        "grid_x", F.floor(F.col("x_m") / grid).cast("int")
    ).withColumn(
        "grid_y", F.floor(F.col("y_m") / grid).cast("int")
    ).withColumn(
        "bin_start", F.col("sample_bin") * 5
    ).withColumn(
        "hour_s",
        (F.floor(F.col("bin_start") / 3600) * 3600).cast("long")
    ).withColumn(
        "observed_seconds",
        F.greatest(
            F.lit(0),
            F.least(
                F.col("bin_start") + 5,
                F.col("end_s_exclusive")
            ) - F.greatest(
                F.col("bin_start"),
                F.col("start_s")
            )
        )
    )

    cells = df.groupBy(
        "event_id", "trajectory_id",
        "grid_x", "grid_y", "hour_s"
    ).agg(
        F.count("*").alias("sampled_points"),
        F.sum("observed_seconds").alias("observed_seconds")
    )

    cells.write.parquet(dst + "/event_cell_hour")

    cells = spark.read.parquet(dst + "/event_cell_hour")

    spatial = cells.groupBy(
        "grid_x", "grid_y"
    ).agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("sampled_points").alias("sampled_points"),
        F.sum("observed_seconds").alias("observed_seconds")
    ).withColumn(
        "center_lon",
        F.lit(lon0) + (F.col("grid_x") + 0.5) * grid / kx
    ).withColumn(
        "center_lat",
        F.lit(lat0) + (F.col("grid_y") + 0.5) * grid / ky
    ).withColumn(
        "waiting_hours",
        F.col("observed_seconds") / 3600
    )

    spatial.write.parquet(dst + "/spatial_grid")

    temporal = cells.groupBy(
        "grid_x", "grid_y", "hour_s"
    ).agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("sampled_points").alias("sampled_points"),
        F.sum("observed_seconds").alias("observed_seconds")
    ).withColumn(
        "hour_utc", F.from_unixtime("hour_s")
    )

    temporal.write.parquet(dst + "/spatial_hourly")

    periodic = cells.withColumn(
        "hour_of_day",
        F.hour(F.from_unixtime("hour_s"))
    ).groupBy(
        "grid_x", "grid_y", "hour_of_day"
    ).agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("observed_seconds").alias("observed_seconds")
    )

    periodic.write.parquet(dst + "/spatial_hour_of_day")

    saved = spark.read.parquet(dst + "/spatial_grid")

    stats = cells.agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("sampled_points").alias("points"),
        F.sum("observed_seconds").alias("seconds")
    ).first()

    totals = saved.agg(
        F.count("*").alias("grids"),
        F.sum("sampled_points").alias("points"),
        F.sum("observed_seconds").alias("seconds")
    ).first()

    duration = events.agg(
        F.sum(
            F.col("end_s_exclusive") - F.col("start_s")
        )
    ).first()[0]

    if LEGACY: assert stats.events == 14786
    if LEGACY: assert stats.flights == 14676
    if LEGACY: assert stats.points == 1927670
    assert totals.points == stats.points
    assert totals.seconds == stats.seconds
    assert 0 < stats.seconds <= duration

    print("Grid size:", grid, "m")
    print("Events:", stats.events)
    print("Flights:", stats.flights)
    print("Sampled points:", stats.points)
    print("Occupied grids:", totals.grids)
    print("Observed waiting hours:", round(stats.seconds/3600, 4))
    print("Event interval hours:", round(duration/3600, 4))
    print("Temporal coverage:", round(stats.seconds/duration, 6))

    saved.orderBy(
        F.desc("observed_seconds")
    ).select(
        "grid_x", "grid_y",
        F.round("center_lat", 5).alias("latitude"),
        F.round("center_lon", 5).alias("longitude"),
        "events", "flights",
        F.round("waiting_hours", 3).alias("waiting_hours")
    ).show(15, truncate=False)

    print("Spatial point conservation: PASS")
    print("Spatial duration conservation: PASS")
    print("SPATIAL_HOTSPOT_MINING_SUCCESS")

finally:
    spark.stop()
