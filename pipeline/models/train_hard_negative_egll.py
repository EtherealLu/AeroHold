# 在训练集中找出被质量模型打高分的负例，分别提高其训练权重，观察误报与召回变化。

import os
import sys
import csv
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
from pyspark.ml import PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

run = sys.argv[1]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
split = root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
parent = root + os.environ.get("ADSB_QUALITY_RUN", "quality-egll-20261129T140914Z")
dst = root + run

spark = SparkSession.builder.appName(
    "ADSB-Hard-Negative-Mining"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

keys = ["airport", "trajectory_id"]
score_udf = F.udf(lambda v: float(v[1]), "double")

try:
    df = spark.read.parquet(src).join(
        spark.read.parquet(split), keys, "inner"
    ).withColumn("label", F.col("hp").cast("double"))

    parent_model = PipelineModel.load(
        parent + "/models/Quality-Context"
    )

    preprocessor = PipelineModel(
        stages=parent_model.stages[:-1]
    )

    # 父模型对负例的得分达到 0.39 时标为难负例。只在拟合时加权，验证集保持原类别分布。
    train = parent_model.transform(
        df.where("split = 'train'")
    ).select(
        "features", "label",
        score_udf("probability").alias("score")
    ).withColumn(
        "hard_negative",
        (F.col("label") == 0) & (F.col("score") >= 0.39)
    ).persist(StorageLevel.DISK_ONLY)

    val = preprocessor.transform(
        df.where("split = 'validation'")
    ).select(
        *keys, "window_id", "features", "label"
    ).persist(StorageLevel.DISK_ONLY)

    if LEGACY: assert train.count() == 250402
    if LEGACY: assert val.count() == 53596

    train.groupBy(
        "label", "hard_negative"
    ).count().orderBy(
        "label", "hard_negative"
    ).show()

    results = []

    for weight in [2.0, 4.0]:
        name = f"Quality-HNM-{int(weight)}"

        weighted = train.withColumn(
            "weight",
            F.when(
                F.col("hard_negative"), weight
            ).otherwise(1.0)
        )

        lr = LogisticRegression(
            maxIter=50,
            regParam=0.01,
            standardization=True,
            weightCol="weight"
        ).fit(weighted)

        model = PipelineModel(
            stages=parent_model.stages[:-1] + [lr]
        )

        model.write().save(dst + "/models/" + name)

        scored = lr.transform(val).select(
            *keys, "window_id", "label",
            score_udf("probability").alias("score")
        ).withColumn(
            "bin", F.floor(F.col("score") * 100).cast("int")
        ).persist(StorageLevel.DISK_ONLY)

        bins = {
            (int(r["bin"]), int(r["label"])): r["count"]
            for r in scored.groupBy("bin", "label").count().collect()
        }

        total_p = sum(n for (b,y),n in bins.items() if y == 1)
        total_n = sum(n for (b,y),n in bins.items() if y == 0)

        candidates = []

        for k in range(101):
            tp = sum(n for (b,y),n in bins.items() if b >= k and y == 1)
            fp = sum(n for (b,y),n in bins.items() if b >= k and y == 0)
            fn = total_p - tp
            tn = total_n - fp
            p = tp / max(tp + fp, 1)
            r = tp / max(tp + fn, 1)
            f = 2*p*r/max(p+r, 1e-12)
            candidates.append((f,p,k,r,tp,fp,fn,tn))

        f,p,k,r,tp,fp,fn,tn = max(candidates)

        aupr = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="score",
            metricName="areaUnderPR"
        ).evaluate(scored)

        print(f"{name}: TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"Precision={p:.6f} Recall={r:.6f} F1={f:.6f}")
        print(f"Threshold={k/100:.2f} AUPR={aupr:.6f}", flush=True)

        results.append([name,k/100,tp,fp,fn,tn,p,r,f,aupr])

        scored.withColumn(
            "prediction", (F.col("bin") >= k).cast("int")
        ).write.parquet(dst + "/validation/" + name)

        scored.unpersist()

    with open(Path("outputs") / run / "validation_metrics.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model","threshold","TP","FP","FN","TN",
            "precision","recall","f1","aupr"
        ])
        writer.writerows(results)

    print("HARD_NEGATIVE_MINING_SUCCESS")

finally:
    spark.stop()
