# 用已训练的模型给希思罗全部窗口打分。全量结果用于运营统计，泛化评价另取测试集。

import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel

spark = SparkSession.builder.appName(
    "ADSB-EGLL-Full-Inference"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = "hdfs:///user/hadoop/adsb/runs/"
dst = root + sys.argv[1] + "/predictions"

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

quality = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["coverage", "max_gap"]
]

keys = ["airport", "trajectory_id"]

score_udf = F.udf(lambda v: float(v[1]), "double")

try:
    df = spark.read.parquet(
        root + "geometry-egll-20261129T111238Z/features"
    ).select(
        *keys, "window_id", "base_lo", "base_hi",
        "hp", *cols, *quality
    ).join(
        spark.read.parquet(
            root + "split-egll-20261129T134908Z/flight_split"
        ).select(*keys, "split"),
        keys,
        "inner"
    )

    for c in cols:
        v = F.col(c).cast("double")
        df = df.withColumn(
            c,
            F.when(~F.isnan(v) & (F.abs(v) < float("inf")), v)
        )

    complete = F.lit(True)

    for c in cols:
        complete = complete & F.col(c).isNotNull()

    df = df.withColumn("complete", complete)

    model = PipelineModel.load(
        root + "rf-egll-20261129T142319Z/models/RF-Multi"
    )

    scored = model.transform(df).select(
        *keys,
        "window_id",
        "base_lo",
        "base_hi",
        "split",
        F.col("hp").cast("int").alias("label"),
        "complete",
        *cols,
        *quality,
        score_udf("probability").alias("score")
    )

    scored.coalesce(8).write.parquet(dst)

    saved = spark.read.parquet(dst)

    stats = saved.agg(
        F.count("*").alias("windows"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("label").alias("reference_positive"),
        F.sum(F.col("complete").cast("int")).alias("complete"),
        F.sum(
            F.when(
                F.floor(F.col("score") * 100) >= 46, 1
            ).otherwise(0)
        ).alias("rf_positive")
    ).first()

    saved.groupBy("split").count().show()

    for key, value in stats.asDict().items():
        print(f"{key}: {value}")

    assert stats.windows == 357920
    assert stats.unique_windows == 357920
    assert stats.flights == 38550
    assert stats.reference_positive == 46524

    print("FULL_EGLL_PREDICTION_SUCCESS")

finally:
    spark.stop()
