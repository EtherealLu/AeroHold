# 用多源训练结果生成源机场与留出机场的窗口分数，保留航班和窗口键供结果对齐。

import os
import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

dataset, run = sys.argv[1:]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
dst = root + run + "/coldstart_scores"

spark = SparkSession.builder.appName(
    "ADSB-Multisource-Inference"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

keys = ["airport", "trajectory_id", "window_id"]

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

fields = keys + [
    "base_lo", "base_hi", "complete"
] + cols + quality

try:
    source = spark.read.parquet(
        root + dataset + "/source"
    ).where("split = 'test'").select(
        *fields,
        F.col("hp").cast("int").alias("label")
    )

    target = spark.read.parquet(
        root + dataset + "/target_features"
    ).select(*fields).withColumn(
        "label", F.lit(None).cast("int")
    )

    df = source.unionByName(target)

    models = {
        "single_score":
            os.environ.get("ADSB_RF_MODEL", root + os.environ.get("ADSB_RF_RUN", "rf-egll-20261129T142319Z") + "/models/RF-Multi"),
        "multi_score":
            root + run + "/models/Multi-RF",
        "balanced_score":
            root + run + "/models/Balanced-RF"
    }

    fields = fields + ["label"]

    for name, path in models.items():
        model = PipelineModel.load(path)

        df = model.transform(df).select(
            *fields,
            vector_to_array("probability")[1].alias(name)
        )

        fields.append(name)

    df.coalesce(12).write.partitionBy(
        "airport"
    ).parquet(dst)

    saved = spark.read.parquet(dst)

    valid = F.lit(True)

    for name in models:
        valid = valid & F.coalesce(
            F.col(name).between(0, 1),
            F.lit(False)
        )

    stats = saved.groupBy("airport").agg(
        F.count("*").alias("windows"),
        F.countDistinct("window_id").alias("unique_windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum(F.col("complete").cast("int")).alias("complete"),
        F.count("label").alias("known_labels"),
        F.sum(valid.cast("int")).alias("valid_scores")
    ).orderBy("airport")

    expected = {
        "EGLL": 53922,
        "EGLC": 5291,
        "EIDW": 17001,
        "LFPG": 278605
    }

    rows = stats.collect()

    assert len(rows) == 4

    for r in rows:
        n = expected[r.airport]
        assert r.windows == r.unique_windows == n
        assert r.valid_scores == n
        assert r.known_labels == (
            0 if r.airport == "LFPG" else n
        )

    stats.show(truncate=False)

    print("Total evaluation windows:", sum(expected.values()))
    print("Models scored:", len(models))
    print("Target labels accessed: No")
    print("Prediction validation: PASS")

finally:
    spark.stop()
