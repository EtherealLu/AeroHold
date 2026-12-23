"""Spark cleaning for API-collected trajectories, same rules as prepare_adsb.py but without labels.

Writes <output>/points, <output>/flights and <output>/point_quality so that the frozen
pipeline (infer_unlabelled.py) can run on them unchanged.

Usage: spark-submit live_prepare.py --input hdfs:///.../live.parquet --output hdfs:///.../live-prepared
"""
import argparse

from pyspark.sql import SparkSession, functions as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--airport", default="EGLL")
    a = ap.parse_args()
    spark = SparkSession.builder.appName("ADSB-Live-API-Prepare").config(
        "spark.sql.session.timeZone", "UTC").getOrCreate()
    try:
        raw = spark.read.parquet(a.input).select(
            F.lit(a.airport).alias("airport"),
            F.col("flight_id").alias("trajectory_id"),
            F.upper(F.trim("callsign")).alias("callsign"),
            "timestamp", "latitude", "longitude", "track", "altitude", "groundspeed", "vertical_rate",
        )
        valid = (F.col("trajectory_id").isNotNull() & F.col("timestamp").isNotNull()
                 & F.col("latitude").between(-90, 90) & F.col("longitude").between(-180, 180))
        profile = F.struct("callsign", "latitude", "longitude", "track", "altitude", "groundspeed", "vertical_rate")
        groups = raw.where(valid).groupBy("airport", "trajectory_id", "timestamp").agg(
            F.min(profile).alias("point"), F.max(profile).alias("last_variant"))
        points = groups.where(F.col("point").eqNullSafe(F.col("last_variant"))).select(
            "airport", "trajectory_id", "timestamp", "point.*")
        points.write.parquet(a.output + "/points")
        points = spark.read.parquet(a.output + "/points")

        callsign = F.when(F.length("callsign") > 0, F.col("callsign"))
        flights = points.groupBy("airport", "trajectory_id").agg(
            F.min(callsign).alias("callsign"), F.countDistinct(callsign).alias("observed_callsigns"),
            F.min("timestamp").alias("track_start"), F.max("timestamp").alias("track_stop"))
        flights.write.parquet(a.output + "/flights")

        q = raw.agg(F.count("*").alias("raw_points"), F.count(F.when(valid, 1)).alias("valid_points")).crossJoin(
            points.agg(F.count("*").alias("clean_points"),
                       F.countDistinct("trajectory_id").alias("trajectories")))
        q.write.json(a.output + "/point_quality")
        q.show(truncate=False)
        print("LIVE_PREPARE_SUCCESS")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
