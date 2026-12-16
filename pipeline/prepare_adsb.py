"""Clean ADS-B arrivals and align the paper's labelled windows in Spark."""

import argparse

from pyspark import StorageLevel
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import LongType


def read_points(spark, sources):
    points = None
    for airport, path in sources:
        current = spark.read.parquet(path).select(
            F.lit(airport).alias("airport"),
            F.col("flight_id").alias("trajectory_id"),
            F.upper(F.trim("callsign")).alias("callsign"),
            "timestamp", "latitude", "longitude", "track", "altitude",
            "groundspeed", "vertical_rate",
        )
        points = current if points is None else points.unionByName(current)
    return points


def read_labels(spark, path, airports):
    raw = spark.read.parquet(path)

    def timestamp(name):
        if isinstance(raw.schema[name].dataType, LongType):
            # The original files store UTC epoch nanoseconds, not integer seconds.
            return F.expr(f"timestamp_micros(`{name}` DIV 1000)")
        return F.col(name).cast("timestamp")

    return raw.select(
        F.upper(F.trim("airport")).alias("airport"),
        F.col("flight_id").alias("label_flight_id"),
        F.col("full_id").alias("window_id"),
        timestamp("start").alias("window_start"),
        timestamp("stop").alias("window_stop"),
        "hp",
    ).where(F.col("airport").isin(airports))


def align_flights(labels, flights, tolerance_s):
    # 同一呼号可跨日复用。先合并同一标注航班的全部窗口边界，再用时间范围筛选同机场的航迹。
    labelled_flights = labels.groupBy("airport", "label_flight_id").agg(
        F.min("window_start").alias("label_start"),
        F.max("window_stop").alias("label_stop"),
        F.max(F.col("hp").cast("int")).alias("positive_flight"),
        F.count("*").alias("label_windows"),
        F.count(F.when(F.col("hp"), 1)).alias("positive_windows"),
    ).withColumn("callsign", F.upper(F.trim(F.regexp_replace("label_flight_id", r"_[^_]+$", ""))))
    eligible = flights.where(F.col("observed_callsigns") == 1)
    tolerance = F.expr(f"INTERVAL {tolerance_s} SECONDS")
    strict = (F.col("label_start") >= F.col("track_start")) & (F.col("label_stop") <= F.col("track_stop"))
    candidates = labelled_flights.join(eligible, ["airport", "callsign"]).where(
        (F.col("label_start") >= F.col("track_start") - tolerance)
        & (F.col("label_stop") <= F.col("track_stop") + tolerance)
    ).groupBy("airport", "label_flight_id").agg(
        F.count("*").alias("candidate_count"),
        F.sum(strict.cast("int")).alias("strict_candidate_count"),
        F.min("trajectory_id").alias("candidate_id"),
    ).withColumn("trajectory_id", F.when(F.col("candidate_count") == 1, F.col("candidate_id"))).drop("candidate_id")
    match = labelled_flights.join(candidates, ["airport", "label_flight_id"], "left").fillna(
        0, subset=["candidate_count", "strict_candidate_count"],
    )
    # 正向唯一仍可能发生多对一关联。反查同一轨迹被选中的次数，把复用和歧义单独计入质控。
    reverse_counts = candidates.where("candidate_count = 1").groupBy("airport", "trajectory_id").agg(
        F.count("*").alias("reverse_count"),
    )
    direct_ids = flights.select("airport", F.col("trajectory_id").alias("label_flight_id")).withColumn(
        "direct_id_hit", F.lit(True),
    )
    return match.join(reverse_counts, ["airport", "trajectory_id"], "left").join(
        direct_ids, ["airport", "label_flight_id"], "left",
    ).fillna(False, subset=["direct_id_hit"]).withColumn(
        "match_status",
        F.when(F.col("candidate_count") == 0, "unmatched")
        .when(F.col("candidate_count") > 1, "ambiguous")
        .when(F.col("reverse_count") > 1, "trajectory_reused")
        .otherwise("matched"),
    ).withColumn("tolerance_seconds", F.lit(tolerance_s))


def run(spark, sources, labels_path, output, tolerance_s):
    raw = read_points(spark, sources)
    valid = (
        F.col("trajectory_id").isNotNull() & (F.length("trajectory_id") > 0)
        & F.col("timestamp").isNotNull()
        & F.col("latitude").between(-90, 90) & F.col("longitude").between(-180, 180)
    )
    point_stats = raw.groupBy("airport").agg(
        F.count("*").alias("raw_points"),
        F.count(F.when(valid, 1)).alias("valid_points_before_dedup"),
    )
    # Collapse identical points, then reject conflicting versions of the same point.
    profile = F.struct("callsign", "latitude", "longitude", "track", "altitude", "groundspeed", "vertical_rate")
    # 同航班同一时刻若各列完全一致可折叠；若观测冲突，任取一条会引入虚假的位置跳变。
    point_groups = raw.where(valid).groupBy("airport", "trajectory_id", "timestamp").agg(
        F.min(profile).alias("point"), F.max(profile).alias("last_variant"),
    )
    cleaned = point_groups.where(F.col("point").eqNullSafe(F.col("last_variant"))).select(
        "airport", "trajectory_id", "timestamp", "point.*",
    )
    cleaned.write.partitionBy("airport").parquet(f"{output}/points")
    points = spark.read.parquet(f"{output}/points")
    clean_stats = points.groupBy("airport").agg(
        F.count("*").alias("clean_points"),
        F.countDistinct(F.to_date("timestamp")).alias("utc_days"),
    )
    point_stats.join(clean_stats, "airport", "left").fillna(0).write.json(f"{output}/point_quality")

    callsign = F.when(F.length("callsign") > 0, F.col("callsign"))
    flights = points.groupBy("airport", "trajectory_id").agg(
        F.min(callsign).alias("callsign"), F.countDistinct(callsign).alias("observed_callsigns"),
        F.min("timestamp").alias("track_start"), F.max("timestamp").alias("track_stop"),
    )
    flights.write.parquet(f"{output}/flights")
    flights = spark.read.parquet(f"{output}/flights")

    labels = read_labels(spark, labels_path, [airport for airport, _ in sources])
    valid_label = (
        F.col("label_flight_id").isNotNull() & (F.length("label_flight_id") > 0)
        & F.col("window_id").isNotNull() & (F.length("window_id") > 0) & F.col("hp").isNotNull()
        & (F.col("window_stop") > F.col("window_start"))
        & (F.col("window_stop").cast("long") - F.col("window_start").cast("long")).between(300, 360)
    )
    valid_labels = labels.where(valid_label).dropDuplicates()
    # 完全相同的行已去重。此时仍重复的窗口键存在冲突，不能按出现顺序决定标签。
    bad_keys = valid_labels.groupBy("airport", "window_id").count().where("count > 1").select("airport", "window_id")
    valid_labels = valid_labels.join(bad_keys, ["airport", "window_id"], "left_anti").persist(StorageLevel.DISK_ONLY)
    if not valid_labels.take(1):
        raise ValueError("No valid label windows for the selected airports. Include at least one labelled airport.")
    label_stats = labels.groupBy("airport").agg(F.count("*").alias("raw_label_windows")).join(
        valid_labels.groupBy("airport").agg(F.count("*").alias("valid_label_windows")), "airport", "left",
    )
    label_stats.fillna(0).write.json(f"{output}/label_quality")

    align_flights(valid_labels, flights, tolerance_s).write.parquet(f"{output}/flight_alignment")
    alignment = spark.read.parquet(f"{output}/flight_alignment")
    matched = F.col("match_status") == "matched"
    quality = alignment.groupBy("airport").agg(
        F.count("*").alias("label_flights"),
        F.sum(F.col("direct_id_hit").cast("int")).alias("direct_id_hits"),
        F.count(F.when(matched, 1)).alias("matched_flights"),
        F.count(F.when(matched & (F.col("strict_candidate_count") == 1), 1)).alias("matched_without_tolerance"),
        F.count(F.when(F.col("match_status") == "unmatched", 1)).alias("unmatched_flights"),
        F.count(F.when(F.col("match_status") == "ambiguous", 1)).alias("ambiguous_flights"),
        F.count(F.when(F.col("match_status") == "trajectory_reused", 1)).alias("reused_trajectory_flights"),
        F.sum("positive_flight").alias("positive_flights"),
        F.count(F.when(matched & (F.col("positive_flight") == 1), 1)).alias("matched_positive_flights"),
        F.sum("label_windows").alias("label_windows"),
        F.sum(F.when(matched, F.col("label_windows")).otherwise(0)).alias("matched_windows"),
        F.sum("positive_windows").alias("positive_windows"),
        F.sum(F.when(matched, F.col("positive_windows")).otherwise(0)).alias("matched_positive_windows"),
        F.first("tolerance_seconds").alias("tolerance_seconds"),
    )
    quality.write.json(f"{output}/alignment_quality")
    quality.orderBy("airport").show(truncate=False)
    mapping = alignment.where(matched).select("airport", "label_flight_id", "trajectory_id")
    if not mapping.take(1):
        raise ValueError(f"No uniquely aligned flights. Inspect {output}/alignment_quality.")
    valid_labels.join(
        mapping, ["airport", "label_flight_id"],
    ).write.partitionBy("airport").parquet(f"{output}/windows")
    valid_labels.unpersist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", action="append", required=True, metavar="AIRPORT=PATH")
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", required=True, help="Use a new HDFS/local directory for each run.")
    parser.add_argument("--tolerance-seconds", type=int, default=120)
    args = parser.parse_args()
    sources = []
    for value in args.trajectory:
        airport, sep, path = value.partition("=")
        airport = airport.upper()
        if not sep or not path or len(airport) != 4 or not airport.isascii() or not airport.isalpha():
            parser.error(f"Expected an ICAO airport code and path, got {value!r}")
        if any(existing == airport for existing, _ in sources):
            parser.error(f"Repeated airport {airport}; use one input file or directory per airport.")
        sources.append((airport, path))
    if args.tolerance_seconds < 0:
        parser.error("--tolerance-seconds must be nonnegative")
    spark = SparkSession.builder.appName("ADSB clean and align").config(
        "spark.sql.session.timeZone", "UTC",
    ).config("spark.sql.legacy.parquet.nanosAsLong", "true").getOrCreate()
    try:
        print(f"ADSB_SPARK_APPLICATION_ID={spark.sparkContext.applicationId}", flush=True)
        run(spark, sources, args.labels, args.output.rstrip("/"), args.tolerance_seconds)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
