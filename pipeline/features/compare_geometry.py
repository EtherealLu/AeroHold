# 对齐两份几何特征输出，检验分桶策略变化后窗口键和特征值是否一致。

import os
import sys
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import DoubleType, FloatType
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

spark = SparkSession.builder.appName(
    "ADSB-Geometry-Comparison"
).getOrCreate()

spark.sparkContext.setLogLevel("WARN")

keys = ["airport", "window_id"]

try:
    a = spark.read.parquet(sys.argv[1]).drop("batch")
    b = spark.read.parquet(sys.argv[2]).drop("batch")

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

        if LEGACY: assert stats.rows == 357920
        assert stats.unique_windows == stats.rows > 0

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
    print("Compared field values:", len(cols)*357920)

    mismatches = {
        c: result[c] for c in cols if result[c] != 0
    }

    print("Mismatched fields:", mismatches)
    print("Mismatched values:", sum(mismatches.values()))

    if LEGACY: assert result["joined_rows"] == 357920
    assert result["missing_fixed"] == 0
    assert result["missing_adaptive"] == 0
    assert not mismatches

    print("Feature equivalence: PASS")

finally:
    spark.stop()
