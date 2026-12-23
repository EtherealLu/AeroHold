# 统一加载已训练的分类模型，保存各模型的窗口分数，供独立评价和案例复核使用。

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel

spark = SparkSession.builder.appName(
    "ADSB-Final-Model-Evaluation"
).config(
    "spark.sql.session.timeZone", "UTC"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
dst = root + sys.argv[1]

models = {
    "lr_base_score": root + os.environ.get("ADSB_BASE_RUN", "baseline-egll-20261129T135540Z") + "/models/LR-Base",
    "lr_multi_score": root + os.environ.get("ADSB_BASE_RUN", "baseline-egll-20261129T135540Z") + "/models/LR-Multi",
    "quality_score": root + os.environ.get("ADSB_QUALITY_RUN", "quality-egll-20261129T140914Z") + "/models/Quality-Context",
    "hnm_score": root + os.environ.get("ADSB_HNM_RUN", "hnm-egll-20261129T141652Z") + "/models/Quality-HNM-4",
    "score": root + os.environ.get("ADSB_RF_RUN", "rf-egll-20261129T142319Z") + "/models/RF-Multi"
}

cols = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

keys = ["airport", "trajectory_id"]

score_udf = F.udf(lambda v: float(v[1]), "double")

try:
    loaded = {
        name: PipelineModel.load(path)
        for name, path in models.items()
    }

    egll = spark.read.parquet(
        root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
    ).join(
        spark.read.parquet(
            root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
        ),
        keys,
        "inner"
    ).where("split = 'test'")

    eglc = spark.read.parquet(
        root + os.environ.get("ADSB_GEOM_EGLC", "geometry-eglc-all-20261128T182900Z") + "/features"
    )

    for name, df, expected, positive, flights in [
        ("egll_test", egll, 53922, 6948, 5783),
        ("eglc_transfer", eglc, 35180, 75, 4364)
    ]:
        df = df.withColumn(
            "label", F.col("hp").cast("double")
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

        df = df.withColumn(
            "rule_prediction",
            F.when(
                (F.col("base_net_turn") >= 240)
                & (F.col("base_direction_consistency") >= 0.75)
                & (F.col("base_coverage") >= 0.8)
                & (F.col("base_max_gap") <= 15),
                1
            ).otherwise(0)
        )

        for field, model in loaded.items():
            df = model.transform(df).select(
                *df.columns,
                score_udf("probability").alias(field)
            )

        out = dst + "/" + name

        df.select(
            *keys,
            "window_id",
            "base_lo",
            "base_hi",
            "label",
            "complete",
            "rule_prediction",
            *cols,
            *models.keys()
        ).coalesce(4).write.parquet(out)

        saved = spark.read.parquet(out)

        stats = saved.agg(
            F.count("*").alias("windows"),
            F.countDistinct("window_id").alias("unique_windows"),
            F.countDistinct("trajectory_id").alias("flights"),
            F.sum("label").alias("positive"),
            F.sum(F.col("complete").cast("int")).alias("complete")
        ).first()

        print(name, flush=True)
        print(stats, flush=True)

        assert stats.windows == stats.unique_windows > 0
        if os.environ.get("ADSB_LEGACY_CHECKS") == "1":
            assert stats.windows == expected
            assert stats.positive == positive
            assert stats.flights == flights

    print("FINAL_PREDICTION_SUCCESS")

finally:
    spark.stop()
