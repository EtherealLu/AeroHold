# 复用质量模型的特征变换，比较九维几何随机森林和补充观测上下文后的随机森林。

import os
import sys
import csv
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

run = sys.argv[1]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
split = root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
parent = root + os.environ.get("ADSB_QUALITY_RUN", "quality-egll-20261129T140914Z")
dst = root + run

spark = SparkSession.builder.appName(
    "ADSB-Nonlinear-Multiscale"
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

    # 复用训练集确定的缺失处理与中心化规则，确保两组森林的区别只来自所用特征。
    transform = parent_model.stages[0]
    context = parent_model.stages[1].getInputCols()

    multi = [
        c for c in context if c.endswith("_centered")
    ]

    assert len(multi) == 9

    train = df.where("split = 'train'").persist(
        StorageLevel.DISK_ONLY
    )

    val = df.where("split = 'validation'").persist(
        StorageLevel.DISK_ONLY
    )

    if LEGACY: assert train.count() == 250402
    if LEGACY: assert val.count() == 53596

    results = []

    for name, inputs in [
        ("RF-Multi", multi),
        ("RF-Context", context)
    ]:
        pipeline = Pipeline(stages=[
            transform,
            VectorAssembler(
                inputCols=inputs,
                outputCol="features"
            ),
            RandomForestClassifier(
                numTrees=32,
                maxDepth=8,
                maxBins=32,
                maxMemoryInMB=64,
                seed=42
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

        # 按 0.01 分箱后只收集各箱的正负例数，扫描 101 个阈值时不必反复读取验证集。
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

        # 元组优先比较 F1；并列时依次优先精确率和更高阈值。测试集不参与选取。
        f,p,k,r,tp,fp,fn,tn = max(candidates)

        aupr = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="score",
            metricName="areaUnderPR"
        ).evaluate(scored)

        print(f"{name}: TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"Precision={p:.6f} Recall={r:.6f} F1={f:.6f}")
        print(f"Threshold={k/100:.2f} AUPR={aupr:.6f}")

        importance = model.stages[-1].featureImportances.toArray()

        print("FEATURE IMPORTANCE")

        for c,v in sorted(
            zip(inputs, importance),
            key=lambda x: -x[1]
        ):
            print(f"{c:40s} {v:.6f}")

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

    print("NONLINEAR_VALIDATION_SUCCESS")

finally:
    spark.stop()
