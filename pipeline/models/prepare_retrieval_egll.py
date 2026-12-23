# 按航班划分提取参考窗口与验证查询，保留几何特征完整性供后续选择性检索使用。

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Retrieval-Reference"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
split = root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
rf = root + os.environ.get("ADSB_RF_RUN", "rf-egll-20261129T142319Z") + "/validation/RF-Multi"
dst = root + sys.argv[1]

keys = ["airport", "trajectory_id"]

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

try:
    df = spark.read.parquet(src).join(
        spark.read.parquet(split), keys, "inner"
    ).withColumn("label", F.col("hp").cast("double"))

    for c in cols:
        v = F.col(c).cast("double")
        df = df.withColumn(
            c, F.when(~F.isnan(v) & (F.abs(v) < float("inf")), v)
        )

    complete = F.lit(True)

    for c in cols:
        complete = complete & F.col(c).isNotNull()

    df = df.withColumn("complete", complete)

    fields = keys + ["window_id", "label", "complete"] + cols

    w = Window.partitionBy(
        *keys, "label"
    ).orderBy(
        F.xxhash64("window_id", F.lit(42)),
        F.col("window_id")
    )

    # 重叠窗口高度相关。每个训练航班每类最多取四个完整窗口，减少长航班对案例库的支配。
    reference = df.where(
        "split = 'train' AND complete"
    ).select(*fields).withColumn(
        "rank", F.row_number().over(w)
    ).where("rank <= 4").drop("rank")

    reference.coalesce(4).write.parquet(dst + "/reference")

    scores = spark.read.parquet(rf).select(
        *keys, "window_id", "label", "score"
    )

    validation = df.where(
        "split = 'validation'"
    ).select(*fields).join(
        scores,
        keys + ["window_id", "label"],
        "inner"
    )

    validation.coalesce(4).write.parquet(dst + "/validation")

    ref = spark.read.parquet(dst + "/reference")
    val = spark.read.parquet(dst + "/validation")

    print("REFERENCE BANK")

    ref.groupBy("label").agg(
        F.count("*").alias("windows"),
        F.countDistinct("trajectory_id").alias("flights")
    ).show()

    print("VALIDATION QUERIES")

    val.groupBy("complete", "label").count().show()

    overlap = ref.select(*keys).distinct().join(
        val.select(*keys).distinct(),
        keys,
        "inner"
    ).count()

    val_count = val.count()
    if LEGACY: assert val_count == 53596
    assert val_count == df.where("split = 'validation'").count() == scores.count()
    assert val.select("window_id").distinct().count() == val_count > 0
    assert not val.where("window_id IS NULL").take(1)
    if LEGACY: assert val.where("label = 1").count() == 6985
    assert overlap == 0

    print("Reference windows:", ref.count())
    print("Flight overlap:", overlap)
    print("RETRIEVAL_DATA_SUCCESS")

finally:
    spark.stop()
