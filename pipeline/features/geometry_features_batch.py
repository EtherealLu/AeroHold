"""Distributed multi-scale geometric trajectory features."""

import argparse
from pyspark.sql import SparkSession, Window, functions as F

FLIGHT = ["airport", "trajectory_id"]
KEY = ["airport", "window_id"]
SCALES = ["short", "base", "long"]
SAMPLE = 5
BUCKET = 120
MAX_GAP = 15


def ratio(a, b):
    """分母缺失或为零时保留空值，避免把缺采样当成零。"""
    return F.when(b > 0, a / b)


def distance(lat1, lon1, lat2, lon2):
    """Haversine distance in metres."""
    dlat = F.radians(lat2 - lat1)
    dlon = F.radians(lon2 - lon1)

    a = (
        F.pow(F.sin(dlat / 2), 2)
        + F.cos(F.radians(lat1))
        * F.cos(F.radians(lat2))
        * F.pow(F.sin(dlon / 2), 2)
    )

    return 2 * 6371008.8 * F.asin(
        F.sqrt(F.when(a.isNotNull(), F.least(F.lit(1.0), F.greatest(F.lit(0.0), a))))
    )


def finite(name):
    c = F.col(name)
    return F.when(
        (~F.isnan(c)) & (F.abs(c) < float("inf")), c
    )


def extract(windows, points):
    """以原标注窗为预测目标，同时计算以它为中心的短、长窗特征。"""
    windows = windows.select(
        *FLIGHT, "window_id", "label_flight_id", "hp",
        F.col("window_start").cast("long").alias("base_lo"),
        F.col("window_stop").cast("long").alias("base_hi")
    )

    windows = windows.withColumn(
        "center",
        F.floor((F.col("base_lo") + F.col("base_hi")) / 2)
    )

    for name, half in [("short", 90), ("long", 360)]:
        windows = windows.withColumn(
            name + "_lo", F.col("center") - half
        ).withColumn(
            name + "_hi", F.col("center") + half - 1
        )

    # Sample once, then reuse across all scales.
    sampled = points.where(
        F.col("track").between(0, 360)
    ).select(
        *FLIGHT,
        "timestamp",
        F.col("timestamp").cast("long").alias("point_s"),
        "latitude", "longitude", "track",
        finite("altitude").alias("altitude"),
        finite("groundspeed").alias("groundspeed")
    ).withColumn(
        "sample_bin", F.floor(F.col("point_s") / SAMPLE)
    ).groupBy(
        *FLIGHT, "sample_bin"
    ).agg(
        F.min(F.struct(
            "point_s", "timestamp", "track",
            "latitude", "longitude",
            "altitude", "groundspeed"
        )).alias("p")
    ).select(
        *FLIGHT, "p.*"
    ).withColumn(
        "bucket", F.floor(F.col("point_s") / BUCKET)
    )

    # 只展开时间窗跨越的桶，按航班与桶等值连接后再裁边，避免把全航班的点与所有窗口两两组合。
    indexed = windows.withColumn(
        "context_lo",
        F.least("short_lo", "base_lo", "long_lo")
    ).withColumn(
        "context_hi",
        F.greatest("short_hi", "base_hi", "long_hi")
    ).withColumn(
        "bucket",
        F.explode(F.sequence(
            F.floor(F.col("context_lo") / BUCKET),
            F.floor(F.col("context_hi") / BUCKET)
        ))
    )

    joined = indexed.join(
        sampled, FLIGHT + ["bucket"]
    ).where(
        F.col("point_s").between(
            F.col("context_lo"), F.col("context_hi")
        )
    )

    order = Window.partitionBy(*KEY).orderBy("point_s")

    for c in ["point_s", "latitude", "longitude", "track"]:
        joined = joined.withColumn(
            "prev_" + c, F.lag(c).over(order)
        )

    joined = joined.withColumn(
        "gap", F.col("point_s") - F.col("prev_point_s")
    ).withColumn(
        "turn",
        F.pmod(
            F.col("track") - F.col("prev_track") + 180,
            F.lit(360)
        ) - 180
    ).withColumn(
        "distance_m",
        distance(
            F.col("prev_latitude"), F.col("prev_longitude"),
            F.col("latitude"), F.col("longitude")
        )
    )

    aggregations = []

    for name in SCALES:
        lo = F.col(name + "_lo")
        hi = F.col(name + "_hi")
        inside = F.col("point_s").between(lo, hi)

        # 长尺度内的相邻点可能跨越短尺度的左边界。只累计两端都在本尺度、且间隔不超过 15 秒的步长。
        same_interval = inside & (F.col("prev_point_s") >= lo)
        valid_step = same_interval & F.col("gap").between(
            1, MAX_GAP
        )

        endpoint = F.struct(
            "point_s", "latitude", "longitude"
        )

        aggregations.extend([
            F.count(F.when(inside, 1))
                .alias(name + "_observed"),

            F.min(F.when(inside, endpoint))
                .alias(name + "_first"),

            F.max(F.when(inside, endpoint))
                .alias(name + "_last"),

            F.max(F.when(same_interval, F.col("gap")))
                .alias(name + "_internal_gap"),

            F.sum(F.when(valid_step, F.col("turn")))
                .alias(name + "_signed_turn"),

            F.sum(F.when(valid_step, F.abs(F.col("turn"))))
                .alias(name + "_absolute_turn"),

            F.sum(F.when(valid_step, F.col("distance_m")))
                .alias(name + "_path_m"),

            F.stddev_pop(F.when(inside, F.col("altitude")))
                .alias(name + "_altitude_std"),

            F.stddev_pop(F.when(inside, F.col("groundspeed")))
                .alias(name + "_speed_std")
        ])

    features = joined.groupBy(*KEY).agg(*aggregations)

    result = windows.join(features, KEY, "left")

    for name in SCALES:
        first = name + "_first"
        last = name + "_last"

        observed = F.col(name + "_observed")
        path = F.col(name + "_path_m")
        signed = F.col(name + "_signed_turn")
        absolute = F.col(name + "_absolute_turn")

        expected = (
            F.floor(F.col(name + "_hi") / SAMPLE)
            - F.floor(F.col(name + "_lo") / SAMPLE) + 1
        )

        result = result.fillna(
            0, subset=[name + "_observed"]
        ).withColumn(
            name + "_coverage", ratio(observed, expected)
        ).withColumn(
            name + "_max_gap",
            F.greatest(
                F.col(name + "_internal_gap"),
                F.col(first + ".point_s") - F.col(name + "_lo"),
                F.col(name + "_hi") - F.col(last + ".point_s")
            )
        ).withColumn(
            name + "_net_turn", F.abs(signed)
        ).withColumn(
            name + "_direction_consistency",
            ratio(F.abs(signed), absolute)
        ).withColumn(
            name + "_displacement_m",
            distance(
                F.col(first + ".latitude"),
                F.col(first + ".longitude"),
                F.col(last + ".latitude"),
                F.col(last + ".longitude")
            )
        ).withColumn(
            name + "_closure",
            F.when(
                (path > 0)
                & (F.col(name + "_max_gap") <= MAX_GAP),
                F.greatest(
                    F.lit(0.0),
                    F.lit(1.0)
                    - F.col(name + "_displacement_m") / path
                )
            )
        ).drop(
            first, last, name + "_internal_gap"
        )

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--airport", default=None)

    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()

    spark = SparkSession.builder.appName(
        "ADSB-Multiscale-Geometry"
    ).config(
        "spark.sql.session.timeZone", "UTC"
    ).getOrCreate()

    try:
        windows = spark.read.parquet(
            args.prepared + "/windows"
        )

        points = spark.read.parquet(
            args.prepared + "/points"
        )

        windows = windows.where(F.col("batch") == args.batch).drop("batch")
        points = points.where(F.col("batch") == args.batch).drop("batch")

        if args.airport:
            windows = windows.where(
                F.col("airport") == args.airport
            )
            points = points.where(
                F.col("airport") == args.airport
            )

        features = extract(windows, points)

        features.write.partitionBy("airport").parquet(
            args.output
        )

        saved = spark.read.parquet(args.output)

        saved.groupBy("airport").agg(
            F.count("*").alias("windows"),
            F.sum(F.col("hp").cast("int"))
                .alias("positive_windows"),
            F.count("base_closure").alias("valid_closure"),
            F.avg("base_coverage").alias("mean_coverage"),
            F.avg("base_closure").alias("mean_closure")
        ).show(truncate=False)

        print("GEOMETRY_FEATURES_SUCCESS")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
