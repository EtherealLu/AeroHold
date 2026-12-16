# 为无标签航迹准备推理所需的数据，后续候选只能用于形态检查，无法直接计算准确率。

import sys
from pyspark.sql import SparkSession, functions as F
from prepare_adsb import read_points

airport, run, divisor = sys.argv[1:4]
divisor = int(divisor)

spark = SparkSession.builder.appName(
    "ADSB-Unlabelled-Preparation"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = "hdfs:///user/hadoop/adsb"
src = f"{root}/raw_rg262144/{airport}.parquet"
dst = f"{root}/runs/{run}/prepared"

try:
    raw = read_points(spark, [(airport, src)])

    raw = raw.where(
        F.pmod(
            F.xxhash64("trajectory_id", F.lit(42)),
            F.lit(divisor)
        ) == 0
    )

    valid = (
        F.col("trajectory_id").isNotNull()
        & (F.length("trajectory_id") > 0)
        & F.col("timestamp").isNotNull()
        & F.col("latitude").between(-90, 90)
        & F.col("longitude").between(-180, 180)
    )

    profile = F.struct(
        "callsign", "latitude", "longitude",
        "track", "altitude", "groundspeed",
        "vertical_rate"
    )

    cleaned = raw.where(valid).groupBy(
        "airport", "trajectory_id", "timestamp"
    ).agg(
        F.min(profile).alias("point"),
        F.max(profile).alias("last_variant")
    ).where(
        F.col("point").eqNullSafe(F.col("last_variant"))
    ).select(
        "airport", "trajectory_id", "timestamp", "point.*"
    )

    cleaned.write.partitionBy("airport").parquet(
        f"{dst}/points"
    )

    points = spark.read.parquet(f"{dst}/points")

    callsign = F.when(
        F.length("callsign") > 0, F.col("callsign")
    )

    flights = points.groupBy(
        "airport", "trajectory_id"
    ).agg(
        F.min(callsign).alias("callsign"),
        F.countDistinct(callsign).alias("observed_callsigns"),
        F.min("timestamp").alias("track_start"),
        F.max("timestamp").alias("track_stop"),
        F.count("*").alias("points")
    )

    flights.write.parquet(f"{dst}/flights")

    flights = spark.read.parquet(f"{dst}/flights")

    flights.agg(
        F.count("*").alias("flights"),
        F.sum("points").alias("clean_points"),
        F.min("track_start").alias("first_timestamp"),
        F.max("track_stop").alias("last_timestamp"),
        F.sum(
            (F.col("observed_callsigns") > 1).cast("int")
        ).alias("multiple_callsign_flights")
    ).show(truncate=False)

    flights.select(
        (
            F.col("track_stop").cast("long")
            - F.col("track_start").cast("long")
        ).alias("duration_s")
    ).summary(
        "min", "25%", "50%", "75%", "max"
    ).show()

    print("UNLABELLED_PREPARATION_SUCCESS")

finally:
    spark.stop()
