# 比较多机场随机森林的训练策略，在验证集确定决策阈值并保存给留出机场推理使用。

import os
import sys
import csv
import json
from pathlib import Path
from pyspark.sql import SparkSession, functions as F
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.functions import vector_to_array


dataset, run = sys.argv[1:]
root = os.environ.get("ADSB_RUNS_ROOT", "hdfs:///user/hadoop/adsb/runs").rstrip("/") + "/"
dst = root + run
out = Path("outputs") / run
out.mkdir(parents=True, exist_ok=True)

spark = SparkSession.builder.appName(
    "ADSB-Multisource-RF"
).config("spark.sql.session.timeZone", "UTC").getOrCreate()

spark.sparkContext.setLogLevel("WARN")

airports = ["EGLL", "EGLC", "EIDW"]

try:
    source = spark.read.parquet(
        os.environ["ADSB_TRAIN_SOURCE"]
    ).withColumn("label", F.col("hp").cast("double"))

    # Redistribute the filtered rows before caching for the two one-core executors.
    train = source.where("split = 'train'").repartition(2).persist(StorageLevel.DISK_ONLY)
    print("Application", spark.sparkContext.applicationId, spark.sparkContext.uiWebUrl, flush=True)
    sizes = train.groupBy(F.spark_partition_id().alias("pid")).count().collect()
    parts = {r.pid: r["count"] for r in sizes}
    expected_train = int(os.environ["ADSB_TRAIN_N"])
    print("Cached train partitions", parts, flush=True)
    if set(parts) != {0, 1} or sum(parts.values()) != expected_train or min(parts.values()) < expected_train * .45:
        raise ValueError(f"Unexpected training partitions {parts}")
    val = source.where("split = 'validation'").persist(StorageLevel.DISK_ONLY)

    if val.count() != int(os.environ["ADSB_VAL_N"]):
        raise ValueError("Validation row count mismatch")

    counts = train.groupBy("airport", "label").count()

    expected = {(a, y) for a in airports for y in (0, 1)}
    if {(r.airport, r.label) for r in counts.collect()} != expected:
        raise ValueError("Training requires both classes at all three source airports")
    if {r.airport for r in val.select("airport").distinct().collect()} != set(airports):
        raise ValueError("Validation airport mismatch")
    keys = ["airport", "trajectory_id"]
    if train.select(*keys).distinct().join(val.select(*keys).distinct(), keys).take(1):
        raise ValueError("Flight appears in training and validation")

    totals = counts.groupBy("label").agg(
        F.sum("count").alias("class_total")
    )

    # 对每个类别，将三座机场的权重总量调成相等，保留该类别在训练集中的总权重。
    weights = counts.join(totals, "label").withColumn(
        "weight", F.col("class_total") / (3 * F.col("count"))
    )

    weights.orderBy("label", "airport").show(truncate=False)

    weighted_train = train.join(
        F.broadcast(weights.select("airport", "label", "weight")),
        ["airport", "label"]
    )

    single = PipelineModel.load(
        os.environ.get("ADSB_RF_MODEL", root + os.environ.get("ADSB_RF_RUN", "rf-egll-20261129T142319Z") + "/models/RF-Multi")
    )

    transform, assembler = single.stages[:2]

    assert len(assembler.getInputCols()) == 9

    models = ["Single-RF", "Multi-RF", "Balanced-RF"]
    results = []
    thresholds = {}

    def evaluate(bins, airport, k):
        tp = sum(n for (a,b,y),n in bins.items()
                 if a == airport and b >= k and y == 1)
        fp = sum(n for (a,b,y),n in bins.items()
                 if a == airport and b >= k and y == 0)
        pos = sum(n for (a,b,y),n in bins.items()
                  if a == airport and y == 1)
        fn = pos - tp

        p = tp / max(tp + fp, 1)
        r = tp / max(pos, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)

        return tp, fp, fn, p, r, f1

    for name in models:
        if name == "Single-RF":
            model = single
        else:
            rf = RandomForestClassifier(
                numTrees=32,
                maxDepth=8,
                maxBins=32,
                maxMemoryInMB=64,
                seed=42
            )

            data = train

            if name == "Balanced-RF":
                rf.setWeightCol("weight")
                data = weighted_train

            sc = spark.sparkContext
            sc.setJobGroup(f"{run}:fit:{name}", f"Train {name}")
            try:
                model = Pipeline(stages=[transform, assembler, rf]).fit(data)
            finally:
                for prop in ("spark.jobGroup.id", "spark.job.description", "spark.job.interruptOnCancel"):
                    sc.setLocalProperty(prop, None)

            model.write().save(dst + "/models/" + name)

        scored = model.transform(val).select(
            "airport", "trajectory_id", "window_id",
            "label", "complete",
            vector_to_array("probability")[1].alias("score")
        ).withColumn(
            "bin", F.floor(F.col("score") * 100).cast("int")
        ).persist(StorageLevel.DISK_ONLY)

        bins = {
            (r.airport, int(r.bin), int(r.label)): r["count"]
            for r in scored.groupBy("airport", "bin", "label").count().collect()
        }

        candidates = []

        for k in range(101):
            values = [evaluate(bins, a, k)[-1] for a in airports]
            candidates.append((sum(values)/len(values), k))

        macro, cut = max(candidates)

        thresholds[name] = {
            "threshold_bin": cut,
            "threshold": cut / 100,
            "macro_f1": macro
        }

        for a in airports:
            results.append([
                name, a, cut/100,
                *evaluate(bins, a, cut)
            ])

        scored.drop("bin").write.parquet(
            dst + "/validation/" + name
        )

        scored.unpersist()

        print(
            name,
            "Threshold:", cut/100,
            "Macro F1:", round(macro, 6),
            flush=True
        )

    with (out / "validation_metrics.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "airport", "threshold", "TP", "FP",
            "FN", "precision", "recall", "f1"
        ])
        writer.writerows(results)

    (out / "thresholds.json").write_text(
        json.dumps(thresholds, indent=2)
    )

    print()
    print(f"{'Model':<16} {'Airport':<6} {'Cut':>6} "
          f"{'Precision':>10} {'Recall':>10} {'F1':>10}")

    for name,a,cut,tp,fp,fn,p,r,f1 in results:
        print(f"{name:<16} {a:<6} {cut:6.2f} "
              f"{p:10.6f} {r:10.6f} {f1:10.6f}")

    train.unpersist()
    val.unpersist()

finally:
    spark.stop()
