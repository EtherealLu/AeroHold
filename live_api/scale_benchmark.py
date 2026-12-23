"""Scaling run for the multi-scale feature job on a fixed EGLL subset.

Same input, same code (fixed 240 s time buckets), only the executor layout changes between
runs. Appends one row per run to outputs/scale-benchmark/scaling.csv and prints the executor
hosts reported by Spark so the two-node placement is visible in the log.

Usage: spark-submit [--total-executor-cores N ...] scale_benchmark.py LABEL [BATCHES]
"""
import csv
import os
import sys
import time
from pathlib import Path

from pyspark.sql import SparkSession, functions as F

sys.path.insert(0, str(Path(os.environ.get("ADSB_HOME", Path(__file__).resolve().parents[1])) / "pipeline" / "features"))
import geometry_features_batch as fixed  # noqa: E402

SRC = "hdfs:///user/hadoop/adsb/runs/partition-egll-20261129T105236Z/partitioned"
label = sys.argv[1]
batches = int(sys.argv[2]) if len(sys.argv) > 2 else 8

spark = SparkSession.builder.appName(f"ADSB-Scaling-{label}").config(
    "spark.sql.session.timeZone", "UTC").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
try:
    sc = spark.sparkContext
    points = spark.read.parquet(SRC + "/points").where(F.col("batch") < batches).drop("batch")
    windows = spark.read.parquet(SRC + "/windows").where(F.col("batch") < batches).drop("batch")
    n_windows = windows.count()
    fixed.BUCKET = 240
    start = time.perf_counter()
    out = f"hdfs:///user/hadoop/adsb/runs/scale-benchmark/{label}"
    fixed.extract(windows, points).write.mode("overwrite").parquet(out)
    elapsed = time.perf_counter() - start
    written = spark.read.parquet(out).count()
    assert written == n_windows, (written, n_windows)

    infos = sc._jsc.sc().statusTracker().getExecutorInfos()  # includes the driver
    hosts = sorted({str(i.host()) for i in infos})
    cores = int(sc.getConf().get("spark.cores.max", "0"))
    print(f"label={label} batches={batches} windows={n_windows} cores_max={cores} "
          f"seconds={elapsed:.2f} app={sc.applicationId} hosts={hosts}", flush=True)

    path = Path(os.environ.get("ADSB_HOME", "/home/hadoop/adsb")) / "outputs" / "scale-benchmark"
    path.mkdir(parents=True, exist_ok=True)
    new = not (path / "scaling.csv").exists()
    with open(path / "scaling.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["label", "app_id", "batches", "windows", "cores_max", "seconds", "hosts"])
        w.writerow([label, sc.applicationId, batches, n_windows, cores, f"{elapsed:.2f}", " ".join(hosts)])
    print("SCALING_RUN_SUCCESS", flush=True)
    time.sleep(int(__import__("os").environ.get("HOLD_UI_SECONDS", "0")))
finally:
    spark.stop()
