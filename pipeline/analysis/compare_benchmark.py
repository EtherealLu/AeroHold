# 按机场、窗口、批次和轮次对齐两组基准输出，逐列检查优化是否改变计算结果。

import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, FloatType

spark = SparkSession.builder.appName(
    "ADSB-Geometry-Comparison"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

keys = ["airport", "window_id", "batch", "repeat"]

try:
    source = spark.read.parquet(
        "hdfs:///user/hadoop/adsb/runs/partition-egll-20261129T105236Z/partitioned/windows"
    )
    expected = 2 * source.where(
        F.col("batch").isin(0, 16, 32, 48)
    ).count()
    assert expected > 0

    a = spark.read.parquet(sys.argv[1])
    b = spark.read.parquet(sys.argv[2])

    assert set(a.columns) == set(b.columns), (
        set(a.columns) - set(b.columns),
        set(b.columns) - set(a.columns)
    )

    cols = [c for c in a.columns if c not in keys]

    for name, df in [("Fixed", a), ("Adaptive", b)]:
        stats = df.agg(
            F.count("*").alias("rows"),
            F.countDistinct(*keys).alias("unique_windows")
        ).first()

        print(name, stats.asDict(), flush=True)

        assert stats.rows == expected
        assert stats.unique_windows == expected

    a = a.withColumn("_present", F.lit(1)).alias("a")
    b = b.withColumn("_present", F.lit(1)).alias("b")

    joined = a.join(b, keys, "full_outer")

    checks = [
        F.count("*").alias("joined_rows"),
        F.sum(
            F.col("a._present").isNull().cast("long")
        ).alias("missing_fixed"),
        F.sum(
            F.col("b._present").isNull().cast("long")
        ).alias("missing_adaptive")
    ]

    for c in cols:
        x = F.col("a." + c)
        y = F.col("b." + c)

        if isinstance(a.schema[c].dataType,
                      (DoubleType, FloatType)):
            equal = x.eqNullSafe(y) | (
                (~F.isnan(x)) & (~F.isnan(y)) &
                (F.abs(x) < float("inf")) &
                (F.abs(y) < float("inf")) &
                (
                    F.abs(x-y) <= F.greatest(
                        F.lit(1e-8),
                        F.lit(1e-9) *
                        F.greatest(F.abs(x), F.abs(y))
                    )
                )
            )
        else:
            equal = x.eqNullSafe(y)

        checks.append(
            F.sum(
                (~F.coalesce(equal, F.lit(False))).cast("long")
            ).alias(c)
        )

    result = joined.agg(*checks).first().asDict()

    print("Joined windows:", result["joined_rows"])
    print("Missing fixed:", result["missing_fixed"])
    print("Missing adaptive:", result["missing_adaptive"])
    print("Compared fields per window:", len(cols))
    print("Compared field values:", len(cols)*expected)

    mismatches = {
        c: result[c] for c in cols if result[c] != 0
    }

    print("Mismatched fields:", mismatches)
    print("Mismatched values:", sum(mismatches.values()))

    assert result["joined_rows"] == expected
    assert result["missing_fixed"] == 0
    assert result["missing_adaptive"] == 0
    assert not mismatches

    print("Feature equivalence: PASS")

finally:
    spark.stop()
