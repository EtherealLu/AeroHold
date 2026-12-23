# 在伦敦城市机场样本上验证 Spark MLlib 的特征与训练流程，独立于希思罗正式评价。

from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName(
    "ADSB-MLlib-Geometry"
).getOrCreate()

root = "hdfs:///user/hadoop/adsb/runs/geometry-eglc-all-20261128T182900Z"

try:
    df = spark.read.parquet(root + "/features")
    df = df.withColumn("label", F.col("hp").cast("double"))

    flights = df.groupBy("trajectory_id").agg(
        F.max("label").alias("positive_flight")
    )

    group = Window.partitionBy("positive_flight")
    order = group.orderBy(
        F.xxhash64("trajectory_id", F.lit(42)),
        "trajectory_id"
    )

    flights = flights.withColumn(
        "n", F.count("*").over(group)
    ).withColumn(
        "rn", F.row_number().over(order)
    ).withColumn(
        "split",
        F.when(
            F.col("rn") <= F.floor(F.col("n") * 0.7),
            "train"
        ).otherwise("test")
    )

    data = df.join(
        flights.select("trajectory_id", "split"),
        "trajectory_id"
    ).cache()

    data.groupBy("split").agg(
        F.count("*").alias("windows"),
        F.countDistinct("trajectory_id").alias("flights"),
        F.sum("label").alias("positive_windows"),
        F.countDistinct(
            F.when(F.col("label") == 1, F.col("trajectory_id"))
        ).alias("positive_flights")
    ).show()

    train = data.where("split = 'train'")
    test = data.where("split = 'test'")

    n = train.count()
    p = train.where("label = 1").count()

    assert 0 < p < n

    train = train.withColumn(
        "weight",
        F.when(F.col("label") == 1, n / (2 * p))
         .otherwise(n / (2 * (n - p)))
    )

    names = ["net_turn", "closure", "direction_consistency"]

    experiments = {
        "LR-Base": [
            f"base_{x}" for x in names
        ],
        "LR-Multi": [
            f"{s}_{x}"
            for s in ["short", "base", "long"]
            for x in names
        ]
    }

    for name, columns in experiments.items():
        filled = [c + "_filled" for c in columns]

        pipeline = Pipeline(stages=[
            Imputer(
                inputCols=columns,
                outputCols=filled,
                strategy="median"
            ),
            VectorAssembler(
                inputCols=filled,
                outputCol="features"
            ),
            LogisticRegression(
                labelCol="label",
                weightCol="weight",
                maxIter=50,
                regParam=0.01
            )
        ])

        model = pipeline.fit(train)
        pred = model.transform(test).cache()

        m = pred.agg(
            F.sum(F.when((F.col("label") == 1) &
                         (F.col("prediction") == 1), 1)
                    .otherwise(0)).alias("tp"),
            F.sum(F.when((F.col("label") == 0) &
                         (F.col("prediction") == 1), 1)
                    .otherwise(0)).alias("fp"),
            F.sum(F.when((F.col("label") == 1) &
                         (F.col("prediction") == 0), 1)
                    .otherwise(0)).alias("fn"),
            F.sum(F.when((F.col("label") == 0) &
                         (F.col("prediction") == 0), 1)
                    .otherwise(0)).alias("tn")
        ).first()

        precision = m.tp / max(m.tp + m.fp, 1)
        recall = m.tp / max(m.tp + m.fn, 1)
        f1 = 2 * m.tp / max(2 * m.tp + m.fp + m.fn, 1)

        aupr = BinaryClassificationEvaluator(
            labelCol="label",
            metricName="areaUnderPR"
        ).evaluate(pred)

        model.write().save(root + "/models/" + name)

        pred.select(
            "airport", "trajectory_id", "window_id",
            "label", "prediction", "probability"
        ).write.parquet(root + "/predictions/" + name)

        print(name)
        print(f"TP={m.tp} FP={m.fp} FN={m.fn} TN={m.tn}")
        print(f"Precision={precision:.6f}")
        print(f"Recall={recall:.6f}")
        print(f"F1={f1:.6f}")
        print(f"AUPR={aupr:.6f}")

        pred.unpersist()

    print("MLLIB_TRAINING_SUCCESS")

finally:
    spark.stop()
