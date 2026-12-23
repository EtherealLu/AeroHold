# 对没有人工标签的航班按时间生成候选窗口，复用训练时的几何特征函数与冻结随机森林。

import os
import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from geometry_features_batch import extract

prepared, run = sys.argv[1:3]

root = "hdfs:///user/hadoop/adsb/runs"
dst = f"{root}/{run}"

spark = SparkSession.builder.appName(
    "ADSB-Unlabelled-Inference"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

try:
    flights = spark.read.parquet(prepared + "/flights")
    points = spark.read.parquet(prepared + "/points")

    windows = flights.select(
        "airport", "trajectory_id",
        F.col("track_start").cast("long").alias("lo"),
        F.col("track_stop").cast("long").alias("hi")
    ).where(
        F.col("hi") - F.col("lo") >= 300
    ).withColumn(
        "base_lo",
        F.explode(F.sequence(
            F.col("lo"),
            F.col("hi") - 300,
            F.lit(123).cast("long")
        ))
    ).withColumn(
        "base_hi",
        F.least(F.col("base_lo") + 357, F.col("hi"))
    ).select(
        "airport", "trajectory_id",
        F.concat_ws(
            ":", "airport", "trajectory_id", "base_lo"
        ).alias("window_id"),
        F.lit(None).cast("string").alias("label_flight_id"),
        F.lit(None).cast("boolean").alias("hp"),
        F.expr("timestamp_seconds(base_lo)").alias("window_start"),
        F.expr("timestamp_seconds(base_hi)").alias("window_stop")
    )

    windows.write.parquet(dst + "/windows")
    windows = spark.read.parquet(dst + "/windows")

    windows.agg(
        F.count("*").alias("generated_windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.count("hp").alias("known_labels")
    ).show()

    features = extract(windows, points)

    features.write.parquet(dst + "/features")
    features = spark.read.parquet(dst + "/features")

    model = PipelineModel.load(
        os.environ.get("ADSB_RF_MODEL", root + "/rf-egll-20261129T142319Z/models/RF-Multi")
    )

    cols = [
        f"{s}_{f}"
        for s in ["short", "base", "long"]
        for f in ["net_turn", "closure", "direction_consistency"]
    ]

    complete = F.lit(True)

    for c in cols:
        complete = (
            complete
            & F.col(c).isNotNull()
            & ~F.isnan(F.col(c))
            & (F.abs(F.col(c)) < float("inf"))
        )

    scored = model.transform(features).withColumn(
        "score", vector_to_array("probability")[1]
    ).withColumn(
        "complete", complete
    ).withColumn(
        "rf_prediction",
        (F.col("score") >= float(os.environ.get("ADSB_RF_THRESHOLD", "0.46"))).cast("int")
    )

    scored.select(
        "airport", "trajectory_id", "window_id",
        "base_lo", "base_hi",
        "base_coverage", "base_max_gap",
        *cols, "complete", "score", "rf_prediction"
    ).coalesce(2).write.parquet(dst + "/predictions")

    saved = spark.read.parquet(dst + "/predictions")

    saved.agg(
        F.count("*").alias("windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.sum(F.col("complete").cast("int")).alias("complete"),
        F.avg("base_coverage").alias("mean_coverage"),
        F.sum("rf_prediction").alias("rf_positive_windows"),
        F.countDistinct(
            F.when(F.col("rf_prediction") == 1,
                   F.col("trajectory_id"))
        ).alias("rf_positive_flights")
    ).show(truncate=False)

    saved.groupBy(
        "complete", "rf_prediction"
    ).count().show()

    assert saved.count() == windows.count()
    assert saved.select("window_id").distinct().count() == windows.count()

    print("UNLABELLED_RF_INFERENCE_SUCCESS")

finally:
    spark.stop()
