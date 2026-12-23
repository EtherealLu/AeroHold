"""Sample whole flights for the two-host RF check, preserving the existing split."""
import sys
from collections import Counter

AIRPORTS = ("EGLL", "EGLC", "EIDW")
SPLITS = ("train", "validation")
KEYS = ["airport", "split", "trajectory_id"]
LIMIT = {0: 120, 1: 40}


def validate(rows):
    flights, counts, records = set(), Counter(), {}
    for r in rows:
        airport, split, flight = (r[k] for k in KEYS)
        if airport not in AIRPORTS or split not in SPLITS or flight is None:
            raise ValueError("Unexpected airport, split or flight")
        if (airport, flight) in flights:
            raise ValueError(f"Repeated flight or split overlap: {airport} {flight}")
        flights.add((airport, flight))
        if r["invalid"] or not 0 <= r["positive"] <= r["windows"] or not r["windows"]:
            raise ValueError(f"Invalid window labels: {airport} {flight}")
        counts[airport, split, int(r["positive"] > 0)] += 1
        records[airport, split, flight] = (r["windows"], r["positive"])
    for airport in AIRPORTS:
        for split in SPLITS:
            for flag, limit in LIMIT.items():
                n = counts[airport, split, flag]
                if not 1 <= n <= limit:
                    raise ValueError(f"{airport} {split} positive_flight={flag}: {n}")
    return records


def main(src, dst):
    from pyspark.sql import SparkSession, Window, functions as F

    def summarize(df):
        hp = F.col("hp").cast("double")
        return df.groupBy(*KEYS).agg(
            F.count("*").alias("windows"),
            F.sum(F.when(hp == 1, 1).otherwise(0)).alias("positive"),
            F.sum(F.when(hp.isin(0, 1), 0).otherwise(1)).alias("invalid"),
        )

    spark = SparkSession.builder.appName("AeroHold-flight-sample").getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("WARN")
    try:
        by_name = sc._jsc.hadoopConfiguration().get("dfs.client.use.datanode.hostname")
        print(sc.applicationId, sc.uiWebUrl, "dfs.client.use.datanode.hostname", by_name, flush=True)
        if by_name != "true":
            raise RuntimeError("Check the HDFS client configuration before reading the source")
        df = spark.read.parquet(src).where(
            F.col("airport").isin(*AIRPORTS) & F.col("split").isin(*SPLITS)
        )
        print("Selecting flights from", src, flush=True)
        order = Window.partitionBy("airport", "split", "flag").orderBy(
            F.xxhash64("trajectory_id"), "trajectory_id"
        )
        selected = (
            summarize(df)
            .withColumn("flag", (F.col("positive") > 0).cast("int"))
            .withColumn("rank", F.row_number().over(order))
            .where(F.col("rank") <= F.when(F.col("flag") == 1, LIMIT[1]).otherwise(LIMIT[0]))
            .persist()
        )
        expected = validate(selected.collect())
        print("Selected flights", len(expected), "writing", dst, flush=True)
        sample = df.join(F.broadcast(selected.select(*KEYS)), KEYS, "left_semi")
        sample.repartition(6).write.mode("errorifexists").parquet(dst)
        selected.unpersist()
        print("Reading the sample back", flush=True)
        written = spark.read.parquet(dst)
        actual = validate(summarize(written).collect())
        if expected != actual or set(written.columns) != set(df.columns):
            raise ValueError("Flight counts, positive windows or columns changed on write")
        print("airport split flights positive_flights windows positive_windows")
        for a in AIRPORTS:
            for s in SPLITS:
                group = [v for (air, split, _), v in actual.items() if (air, split) == (a, s)]
                print(a, s, len(group), sum(p > 0 for _, p in group),
                      sum(n for n, _ in group), sum(p for _, p in group))
        print("No train/validation flight overlap. Sample verified.", flush=True)
    finally:
        spark.stop()


if __name__ == "__main__":
    main(*sys.argv[1:])
