# 固定四个批次并重复两轮，比较 120 秒桶、240 秒桶与复用预计算计划的自适应连接。

import sys
import csv
import time
from pathlib import Path
from pyspark.sql import SparkSession, functions as F

import geometry_features_batch as fixed
from geometry_features_adaptive import extract

spark = SparkSession.builder.appName(
    "ADSB-Temporal-Plan-Reuse"
).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

root = "hdfs:///user/hadoop/adsb/runs/"
src = root + "partition-egll-20261129T105236Z/partitioned"
plan = root + sys.argv[1] + "/plans"
dst = root + sys.argv[2]

out = Path("outputs") / sys.argv[2]
out.mkdir(parents=True, exist_ok=True)

points = spark.read.parquet(src + "/points")
windows = spark.read.parquet(src + "/windows")

assert fixed.BUCKET == 120

methods = ["fixed120", "fixed240", "adaptive"]
batches = [0, 16, 32, 48]

try:
    with (out / "benchmark.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["repeat", "batch", "method", "seconds"])

        for repeat in range(2):
            for i, batch in enumerate(batches):
                p = points.where(F.col("batch") == batch).drop("batch")
                w = windows.where(F.col("batch") == batch).drop("batch")

                order = methods[i % 3:] + methods[:i % 3]
                if repeat:
                    order = order[::-1]

                for method in order:
                    start = time.perf_counter()

                    if method == "adaptive":
                        widths = spark.read.parquet(
                            f"{plan}/batch={batch}"
                        ).select(
                            "airport", "trajectory_id", "bucket_s"
                        )

                        result = extract(w, p, widths)
                    else:
                        fixed.BUCKET = int(method[5:])
                        result = fixed.extract(w, p)

                    result.write.mode("overwrite").partitionBy(
                        "airport"
                    ).parquet(
                        f"{dst}/{method}/repeat={repeat}/batch={batch}"
                    )

                    elapsed = time.perf_counter() - start
                    fixed.BUCKET = 120

                    writer.writerow([
                        repeat, batch, method, elapsed
                    ])
                    f.flush()

                    print(
                        repeat, batch, method,
                        round(elapsed, 3), flush=True
                    )
finally:
    spark.stop()
