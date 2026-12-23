# 续跑分批时序连接实验。沿用原批次和分桶方案，保留已完成批次的结果供逐批核对。

import os
import sys
import time
from bisect import bisect_left, bisect_right
from pyspark.sql import SparkSession, functions as F

from geometry_features_batch import extract as fixed_extract
from geometry_features_adaptive import extract as adaptive_extract
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = "hdfs:///user/hadoop/adsb/runs"
src = root + "/partition-egll-20261129T105236Z/partitioned"
dst = root + "/" + sys.argv[1]

spark = SparkSession.builder.appName(
    "ADSB-Cost-Adaptive-Temporal-Join"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

keys = ["airport", "trajectory_id"]

def choose_width(times, intervals):
    t = sorted(times or [])
    # 代价取候选点对数加八倍窗口副本数。系数 8 是实验启发值，实际收益另用批次计时检验。
    options = []

    for b in [30, 60, 120, 240, 480]:
        pairs = copies = 0

        for lo, hi in intervals:
            a = lo // b
            z = hi // b

            pairs += (
                bisect_left(t, (z+1)*b)
                - bisect_left(t, a*b)
            )

            copies += z-a+1

        options.append((pairs+8*copies, b, pairs, copies))

    cost, b, pairs, copies = min(options)
    fixed = next(r for r in options if r[1] == 120)

    exact = sum(
        bisect_right(t, hi)-bisect_left(t, lo)
        for lo, hi in intervals
    )

    return (
        b, pairs, copies, cost,
        fixed[2], fixed[3], fixed[0],
        exact, len(intervals)
    )

choose = F.udf(
    choose_width,
    """struct<
    bucket_s:int,
    candidate_pairs:long,
    window_copies:long,
    cost:long,
    fixed_pairs:long,
    fixed_copies:long,
    fixed_cost:long,
    exact_pairs:long,
    windows:long>"""
)

def make_plan(points, windows):
    times = points.where(
        F.col("track").between(0, 360)
    ).withColumn(
        "point_s", F.col("timestamp").cast("long")
    ).withColumn(
        "sample_bin", F.floor(F.col("point_s")/5)
    ).groupBy(
        *keys, "sample_bin"
    ).agg(
        F.min("point_s").alias("point_s")
    ).groupBy(*keys).agg(
        F.collect_list("point_s").alias("times")
    )

    contexts = windows.withColumn(
        "center",
        F.floor(
            (F.col("window_start").cast("long")
             + F.col("window_stop").cast("long"))/2
        )
    ).groupBy(*keys).agg(
        F.collect_list(
            F.struct(
                (F.col("center")-360).alias("lo"),
                (F.col("center")+359).alias("hi")
            )
        ).alias("intervals")
    )

    return contexts.join(
        times, keys, "left"
    ).withColumn(
        "plan", choose("times", "intervals")
    ).select(*keys, "plan.*")

def fixed_run(windows, points, batch):
    start = time.perf_counter()

    fixed_extract(windows, points).write.mode(
        "overwrite"
    ).partitionBy("airport").parquet(
        f"{dst}/benchmark-fixed/batch={batch}"
    )

    elapsed = time.perf_counter()-start
    print(f"FIXED_BENCHMARK batch={batch} seconds={elapsed:.3f}",
          flush=True)

try:
    all_points = spark.read.parquet(src + "/points")
    all_windows = spark.read.parquet(src + "/windows")

    def completed(path):
        jvm = spark._jvm
        p = jvm.org.apache.hadoop.fs.Path(path + "/_SUCCESS")
        fs = p.getFileSystem(spark._jsc.hadoopConfiguration())
        return fs.exists(p)

    for batch in range(64):
        ready = (
            completed(f"{dst}/plans/batch={batch}")
            and completed(f"{dst}/features/batch={batch}")
        )

        if batch in [0, 16, 32, 48]:
            ready = ready and completed(
                f"{dst}/benchmark-fixed/batch={batch}"
            )

        if ready:
            print(f"SKIP_COMPLETED batch={batch}", flush=True)
            continue

        points = all_points.where(
            F.col("batch") == batch
        ).drop("batch")

        windows = all_windows.where(
            F.col("batch") == batch
        ).drop("batch")

        if batch in [0, 32]:
            fixed_run(windows, points, batch)

        start = time.perf_counter()

        planpath = f"{dst}/plans/batch={batch}"

        make_plan(points, windows).write.mode(
            "overwrite"
        ).parquet(planpath)

        plan = spark.read.parquet(planpath)

        widths = plan.select(
            *keys, "bucket_s"
        )

        planned = time.perf_counter()

        adaptive_extract(
            windows, points, widths
        ).write.mode(
            "overwrite"
        ).partitionBy("airport").parquet(
            f"{dst}/features/batch={batch}"
        )

        end = time.perf_counter()

        print(
            f"ADAPTIVE_BATCH {batch+1}/64 "
            f"planning={planned-start:.3f}s "
            f"features={end-planned:.3f}s "
            f"total={end-start:.3f}s",
            flush=True
        )

        if batch in [16, 48]:
            fixed_run(windows, points, batch)

    plan = spark.read.parquet(dst + "/plans")
    features = spark.read.parquet(dst + "/features")

    print("BUCKET DISTRIBUTION")
    plan.groupBy("bucket_s").count().orderBy(
        "bucket_s"
    ).show()

    plan.agg(
        F.count("*").alias("flights"),
        *[F.sum(c).alias(c) for c in [
            "windows", "candidate_pairs",
            "window_copies", "cost",
            "fixed_pairs", "fixed_copies",
            "fixed_cost", "exact_pairs"
        ]]
    ).show(truncate=False)

    if LEGACY: assert plan.count() == 38550
    features_count = features.count()
    if LEGACY: assert features_count == 357920
    assert features.select("window_id").distinct().count() == features_count > 0
    assert not features.where("window_id IS NULL").take(1)

    print("EGLL_ADAPTIVE_FULL_SUCCESS")

finally:
    spark.stop()
