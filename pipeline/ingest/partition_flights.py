# 对航迹点和标注窗口使用相同的机场与航班哈希键，让同一航班的两类记录落入同一批。

import argparse
from pyspark.sql import SparkSession, functions as F

parser = argparse.ArgumentParser()
parser.add_argument("--prepared", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--buckets", type=int, default=16)
args = parser.parse_args()

spark = SparkSession.builder.appName(
    "ADSB-FlightPartition"
).getOrCreate()

try:
    for name in ["points", "windows"]:
        df = spark.read.parquet(f"{args.prepared}/{name}")

        df = df.withColumn(
            "batch",
            F.pmod(
                F.xxhash64("airport", "trajectory_id"),
                F.lit(args.buckets)
            ).cast("int")
        )

        df.repartition(args.buckets, "batch").write.partitionBy(
            "batch"
        ).parquet(f"{args.output}/{name}")

    spark.read.parquet(
        f"{args.output}/windows"
    ).groupBy("batch").agg(
        F.count("*").alias("windows"),
        F.sum(F.col("hp").cast("int")).alias("positive")
    ).orderBy("batch").show(32, truncate=False)

finally:
    spark.stop()
