# 在相同的航班划分上比较规则法、单尺度与多尺度逻辑回归，保存验证集指标。

import os
import sys
import csv
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

run = sys.argv[1]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
split = root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
dst = root + run

spark = SparkSession.builder.appName(
    "ADSB-EGLL-Baseline"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

base = [
    "base_net_turn",
    "base_closure",
    "base_direction_consistency"
]

multi = [
    f"{s}_{f}"
    for s in ["short", "base", "long"]
    for f in ["net_turn", "closure", "direction_consistency"]
]

keys = ["airport", "trajectory_id"]

score_udf = F.udf(lambda v: float(v[1]), "double")

def metrics(tp, fp, fn, tn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-12)
    return p, r, f

def evaluate(name, df, threshold, aupr=None):
    a = df.agg(
        F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 1), 1).otherwise(0)),
        F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 1), 1).otherwise(0)),
        F.sum(F.when((F.col("label") == 1) & (F.col("prediction") == 0), 1).otherwise(0)),
        F.sum(F.when((F.col("label") == 0) & (F.col("prediction") == 0), 1).otherwise(0))
    ).first()

    tp, fp, fn, tn = a
    p, r, f = metrics(tp, fp, fn, tn)

    print(f"{name}: TP={tp} FP={fp} FN={fn} TN={tn}")
    print(f"Precision={p:.6f} Recall={r:.6f} F1={f:.6f}")
    if aupr is not None:
        print(f"Threshold={threshold:.2f} AUPR={aupr:.6f}")

    return [name, threshold, tp, fp, fn, tn, p, r, f, aupr]

try:
    df = spark.read.parquet(src).join(
        spark.read.parquet(split), keys, "inner"
    ).withColumn("label", F.col("hp").cast("double"))

    for c in multi:
        v = F.col(c).cast("double")
        df = df.withColumn(
            c, F.when(~F.isnan(v) & (F.abs(v) < float("inf")), v)
        )

    cols = keys + [
        "window_id", "label", "split",
        "base_coverage", "base_max_gap"
    ] + multi

    train = df.where("split = 'train'").select(
        *cols
    ).persist(StorageLevel.DISK_ONLY)

    val = df.where("split = 'validation'").select(
        *cols
    ).persist(StorageLevel.DISK_ONLY)

    if LEGACY: assert train.count() == 250402
    if LEGACY: assert val.count() == 53596

    results = []

    rule = val.withColumn(
        "prediction",
        F.when(
            (F.col("base_net_turn") >= 240)
            & (F.col("base_direction_consistency") >= 0.75)
            & (F.col("base_coverage") >= 0.8)
            & (F.col("base_max_gap") <= 15),
            1
        ).otherwise(0)
    )

    results.append(evaluate("Rule", rule, None))

    for name, features in [
        ("LR-Base", base),
        ("LR-Multi", multi)
    ]:
        filled = [c + "_filled" for c in features]

        pipeline = Pipeline(stages=[
            Imputer(
                strategy="median",
                inputCols=features,
                outputCols=filled
            ),
            VectorAssembler(
                inputCols=filled,
                outputCol="features"
            ),
            LogisticRegression(
                maxIter=50,
                regParam=0.01,
                standardization=True
            )
        ])

        model = pipeline.fit(train)
        model.write().save(dst + "/models/" + name)

        scored = model.transform(val).select(
            *keys, "window_id", "label",
            score_udf("probability").alias("score")
        ).withColumn(
            "bin", F.floor(F.col("score") * 100).cast("int")
        ).persist(StorageLevel.DISK_ONLY)

        bins = {
            (int(r["bin"]), int(r["label"])): r["count"]
            for r in scored.groupBy("bin", "label").count().collect()
        }

        total_p = sum(n for (b, y), n in bins.items() if y == 1)
        total_n = sum(n for (b, y), n in bins.items() if y == 0)

        candidates = []

        for k in range(101):
            tp = sum(n for (b, y), n in bins.items() if b >= k and y == 1)
            fp = sum(n for (b, y), n in bins.items() if b >= k and y == 0)
            p, r, f = metrics(tp, fp, total_p-tp, total_n-fp)
            candidates.append((f, p, k))

        best = max(candidates)[2]

        aupr = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="score",
            metricName="areaUnderPR"
        ).evaluate(scored)

        pred = scored.withColumn(
            "prediction", (F.col("bin") >= best).cast("int")
        )

        results.append(evaluate(name, pred, best/100, aupr))

        pred.write.parquet(dst + "/validation/" + name)
        scored.unpersist()

    header = [
        "model", "threshold", "TP", "FP", "FN", "TN",
        "precision", "recall", "f1", "aupr"
    ]

    with open(Path("outputs") / run / "validation_metrics.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(results)

    print("BASELINE_VALIDATION_SUCCESS")

finally:
    spark.stop()
