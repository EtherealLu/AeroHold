# 将几何特征缺失、观测覆盖率和最大间隔纳入对照，检验采样质量对分类的影响。

import os
import sys
import csv
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark import StorageLevel
from pyspark.ml import Pipeline
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

run = sys.argv[1]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
src = root + os.environ.get("ADSB_GEOM_EGLL", "geometry-egll-20261129T111238Z") + "/features"
split = root + os.environ.get("ADSB_SPLIT_RUN", "split-egll-20261129T134908Z") + "/flight_split"
dst = root + run

spark = SparkSession.builder.appName(
    "ADSB-Quality-Gated-Multiscale"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

scales = ["short", "base", "long"]
geometry = ["net_turn", "closure", "direction_consistency"]

multi = [f"{s}_{f}" for s in scales for f in geometry]
quality = [f"{s}_{f}" for s in scales for f in ["coverage", "max_gap"]]
keys = ["airport", "trajectory_id"]

score_udf = F.udf(lambda v: float(v[1]), "double")

def metrics(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2*p*r/max(p+r, 1e-12)

try:
    df = spark.read.parquet(src).join(
        spark.read.parquet(split), keys, "inner"
    ).withColumn("label", F.col("hp").cast("double"))

    cols = keys + ["window_id", "label", "split"] + multi + quality

    train = df.where("split = 'train'").select(
        *cols
    ).persist(StorageLevel.DISK_ONLY)

    val = df.where("split = 'validation'").select(
        *cols
    ).persist(StorageLevel.DISK_ONLY)

    if LEGACY: assert train.count() == 250402
    if LEGACY: assert val.count() == 53596

    clean = train.select(*[
        F.when(
            ~F.isnan(F.col(c).cast("double"))
            & (F.abs(F.col(c)) < float("inf")),
            F.col(c).cast("double")
        ).alias(c)
        for c in multi
    ])

    # 只从训练样本估算中位数。将其固定在变换表达式里，避免测试数据参与缺失值处理。
    quantiles = clean.approxQuantile(multi, [0.5], 0.001)
    assert all(len(v) == 1 for v in quantiles)

    medians = dict(zip(multi, [v[0] for v in quantiles]))

    expr = []
    qcols = []
    rawcols = []
    gatedcols = []
    missingcols = []

    for s in scales:
        cov = s + "_coverage"
        gap = s + "_max_gap"
        q = s + "_reliability"

        expr.append(f"""
            CASE WHEN {cov} BETWEEN 0 AND 1.000001
                 AND {gap} BETWEEN 0 AND 1E308
            THEN least(1D, {cov}) * 15D / greatest(15D, {gap})
            ELSE 0D END AS {q}
        """)

        qcols.append(q)

    for c in multi:
        valid = f"({c} IS NOT NULL AND abs({c}) <= 1E308)"
        raw = c + "_centered"
        missing = c + "_missing"
        gate = c + "_gated"

        expr.append(f"""
            CASE WHEN {valid}
            THEN CAST({c} AS DOUBLE) - ({medians[c]})
            ELSE 0D END AS {raw}
        """)

        expr.append(f"""
            CASE WHEN {valid}
            THEN 0D ELSE 1D END AS {missing}
        """)

        rawcols.append(raw)
        missingcols.append(missing)
        gatedcols.append(gate)

    gates = [
        f"{c}_centered * {c.split('_')[0]}_reliability AS {c}_gated"
        for c in multi
    ]

    statement = (
        "SELECT *, " + ", ".join(gates)
        + " FROM (SELECT *, " + ", ".join(expr)
        + " FROM __THIS__) q"
    )

    transform = SQLTransformer(statement=statement)
    qfeatures = qcols + missingcols

    configs = [
        ("Quality-Only", qfeatures),
        ("Quality-Context", rawcols + qfeatures),
        ("Quality-Multi", gatedcols + qfeatures)
    ]

    results = []

    for name, inputs in configs:
        pipeline = Pipeline(stages=[
            transform,
            VectorAssembler(inputCols=inputs, outputCol="features"),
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

        total_p = sum(n for (b,y),n in bins.items() if y == 1)
        total_n = sum(n for (b,y),n in bins.items() if y == 0)

        candidates = []

        for k in range(101):
            tp = sum(n for (b,y),n in bins.items() if b >= k and y == 1)
            fp = sum(n for (b,y),n in bins.items() if b >= k and y == 0)
            fn = total_p - tp
            tn = total_n - fp
            p,r,f = metrics(tp,fp,fn)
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

    print("QUALITY_MULTISCALE_SUCCESS")

finally:
    spark.stop()
