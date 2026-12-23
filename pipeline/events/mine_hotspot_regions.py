# 按驻留时间降序选取累计占比达到一半的网格，按上下左右相邻关系合并为热点区域。

import os
import sys
from collections import deque
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder.appName(
    "ADSB-Hotspot-Region-Mining"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
hotspot = root + sys.argv[1]
spatial = root + sys.argv[2]
dst = root + sys.argv[3]

try:
    grid = spark.read.parquet(hotspot + "/spatial_grid")

    rows = grid.select(
        "grid_x", "grid_y", "observed_seconds"
    ).orderBy(
        F.desc("observed_seconds"),
        "grid_x", "grid_y"
    ).collect()

    total = sum(r.observed_seconds for r in rows)
    selected = {}
    accumulated = 0

    for r in rows:
        key = (r.grid_x, r.grid_y)
        selected[key] = r.observed_seconds
        accumulated += r.observed_seconds

        if accumulated >= total * 0.5:
            break

    # 仅共边的网格相连，角点相接的两块空域保持分离。取最小坐标为起点使遍历可复现。
    pending = set(selected)
    components = []

    while pending:
        seed = min(pending)
        pending.remove(seed)

        queue = deque([seed])
        component = []

        while queue:
            x, y = queue.popleft()
            component.append((x, y))

            for p in [
                (x-1, y), (x+1, y),
                (x, y-1), (x, y+1)
            ]:
                if p in pending:
                    pending.remove(p)
                    queue.append(p)

        components.append(component)

    components.sort(
        key=lambda c: (
            -sum(selected[p] for p in c),
            min(c)
        )
    )

    mapping = []

    for i, component in enumerate(components, 1):
        region = f"R{i:02d}"

        for x, y in component:
            mapping.append((x, y, region))

    regions = spark.createDataFrame(
        mapping,
        "grid_x int, grid_y int, region_id string"
    )

    regions.join(
        grid, ["grid_x", "grid_y"]
    ).write.parquet(dst + "/region_cells")

    cells = spark.read.parquet(
        hotspot + "/event_cell_hour"
    ).join(
        F.broadcast(regions),
        ["grid_x", "grid_y"],
        "inner"
    )

    summary = cells.groupBy("region_id").agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.countDistinct(
            F.struct("grid_x", "grid_y")
        ).alias("grids"),
        F.sum("observed_seconds").alias("observed_seconds")
    ).withColumn(
        "waiting_hours", F.col("observed_seconds") / 3600
    ).withColumn(
        "area_km2", F.col("grids") * 4
    ).withColumn(
        "duration_share", F.col("observed_seconds") / total
    )

    summary.write.parquet(dst + "/region_summary")

    cells.groupBy(
        "region_id", "event_id", "trajectory_id"
    ).agg(
        F.sum("observed_seconds").alias("observed_seconds")
    ).write.parquet(dst + "/region_events")

    cells.withColumn(
        "hour_of_day",
        F.hour(F.from_unixtime("hour_s"))
    ).groupBy(
        "region_id", "hour_of_day"
    ).agg(
        F.countDistinct("event_id").alias("events"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("observed_seconds").alias("observed_seconds")
    ).write.parquet(dst + "/region_periodic")

    saved = spark.read.parquet(dst + "/region_summary")

    assert saved.agg(
        F.sum("observed_seconds")
    ).first()[0] == accumulated

    assert sum(map(len, components)) == len(selected)

    print("Occupied grids:", len(rows))
    print("Hotspot grids:", len(selected))
    print("Connected regions:", len(components))
    print("Duration share:", round(accumulated/total, 6))

    saved.orderBy(
        F.desc("observed_seconds")
    ).select(
        "region_id", "grids", "events", "flights",
        "area_km2",
        F.round("waiting_hours", 2).alias("hours"),
        F.round("duration_share", 4).alias("share")
    ).show(15, truncate=False)

    if len(sys.argv) > 4:
        peak = int(sys.argv[4])
    else:
        # 从真实事件的起止点求首个并发峰值，结束时刻不计入区间。
        changes = {}
        for r in spark.read.parquet(spatial + "/event_spatial_quality").select(
            "start_s", "end_s_exclusive"
        ).toLocalIterator():
            changes[r.start_s] = changes.get(r.start_s, 0) + 1
            changes[r.end_s_exclusive] = changes.get(r.end_s_exclusive, 0) - 1
        current = best = 0
        peak = None
        for t in sorted(changes):
            current += changes[t]
            if current > best:
                best, peak = current, t
        if peak is None:
            raise ValueError("Missing event intervals")

    events = spark.read.parquet(
        spatial + "/event_spatial_quality"
    ).where(
        (F.col("start_s") <= peak)
        & (F.col("end_s_exclusive") > peak)
    )

    n_peak = events.count()
    assert events.select("trajectory_id").distinct().count() == n_peak > 0
    if os.environ.get("ADSB_LEGACY_CHECKS") == "1":
        assert n_peak == 23

    points = spark.read.parquet(
        spatial + "/event_points"
    ).join(
        F.broadcast(events.select("event_id")),
        "event_id",
        "inner"
    )

    points.write.parquet(dst + "/peak_tracks")

    w = Window.partitionBy("event_id").orderBy(
        F.abs(F.col("point_s") - peak),
        "point_s", "timestamp"
    )

    snapshot = points.withColumn(
        "time_offset_s", F.col("point_s") - peak
    ).withColumn(
        "rank", F.row_number().over(w)
    ).where("rank = 1").drop("rank").withColumn(
        "position_valid",
        F.abs(F.col("time_offset_s")) <= 10
    )

    snapshot.write.parquet(dst + "/peak_snapshot")

    snapshot = spark.read.parquet(dst + "/peak_snapshot")

    assert snapshot.count() == n_peak

    print("Peak concurrent flights:", events.count())
    print("Peak trajectory points:", points.count())
    print("Peak positions within 10 seconds:",
          snapshot.where("position_valid").count())
    print("Region duration conservation: PASS")
    print("HOTSPOT_REGION_MINING_SUCCESS")

finally:
    spark.stop()
