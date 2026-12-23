"""Score aligned ADS-B windows with a transparent heading-turn rule in Spark."""

import argparse

from pyspark.sql import SparkSession, Window, functions as F


def ratio(numerator, denominator):
    return F.when(denominator > 0, numerator / denominator)


def score(windows, points, args):
    flight_key = ["airport", "trajectory_id"]
    window_key = ["airport", "window_id"]
    windows = windows.withColumn("start_s", F.col("window_start").cast("long")).withColumn(
        "stop_s", F.col("window_stop").cast("long"),
    )
    # A time bucket makes the association an equi-join before exact range filtering.
    bucket_seconds = 120
    indexed = windows.select(
        *flight_key, "window_id", "start_s", "stop_s",
        F.explode(F.sequence(F.floor(F.col("start_s") / bucket_seconds),
                             F.floor(F.col("stop_s") / bucket_seconds))).alias("bucket"),
    )
    eligible = points.select(*flight_key, "track", F.col("timestamp").cast("long").alias("point_s")).where(
        F.col("track").between(0, 360),
    )
    # Pick one observed point per sampling bin, regardless of the raw point cadence.
    sampled = eligible.groupBy(*flight_key, F.floor(F.col("point_s") / args.sample_seconds)).agg(
        F.min(F.struct("point_s", "track")).alias("sample"),
    ).select(*flight_key, "sample.*").withColumn("bucket", F.floor(F.col("point_s") / bucket_seconds))
    window_points = indexed.join(sampled, [*flight_key, "bucket"]).where(
        F.col("point_s").between(F.col("start_s"), F.col("stop_s")),
    )
    order = Window.partitionBy(*window_key).orderBy("point_s")
    delta = F.pmod(F.col("track") - F.lag("track").over(order) + 180.0, F.lit(360.0)) - 180.0
    steps = window_points.withColumn("gap_s", F.col("point_s") - F.lag("point_s").over(order)).withColumn(
        "turn_deg", F.when(F.col("gap_s").between(1, args.max_gap_seconds), delta),
    )
    features = steps.groupBy(*window_key).agg(
        F.count("*").alias("observed_points"),
        F.min("point_s").alias("first_observed_s"),
        F.max("point_s").alias("last_observed_s"),
        F.max("gap_s").alias("internal_max_gap_s"),
        F.sum("turn_deg").alias("signed_turn_deg"),
        F.sum(F.abs("turn_deg")).alias("absolute_turn_deg"),
    )
    result = windows.join(features, window_key, "left").fillna(0, subset=[
        "observed_points", "signed_turn_deg", "absolute_turn_deg",
    ]).withColumn(
        "expected_points",
        F.floor(F.col("stop_s") / args.sample_seconds) - F.floor(F.col("start_s") / args.sample_seconds) + 1,
    ).withColumn("coverage", ratio(F.col("observed_points"), F.col("expected_points"))).withColumn(
        "max_gap_s", F.greatest("internal_max_gap_s", F.col("first_observed_s") - F.col("start_s"),
                               F.col("stop_s") - F.col("last_observed_s")),
    ).withColumn(
        "direction_consistency", ratio(F.abs(F.col("signed_turn_deg")), F.col("absolute_turn_deg")),
    )
    sufficient = ((F.col("observed_points") >= 2) & (F.col("coverage") >= args.min_coverage)
                  & (F.col("max_gap_s") <= args.max_gap_seconds))
    rule = (F.abs(F.col("signed_turn_deg")) >= args.min_turn_deg) & (
        F.col("direction_consistency") >= args.min_direction_consistency
    )
    return result.withColumn("sufficient_points", F.coalesce(sufficient, F.lit(False))).withColumn(
        "predicted_hp", F.coalesce(F.col("sufficient_points") & rule, F.lit(False)),
    )


def temporal_iou(predictions):
    # Sweep window endpoints per flight so overlapping positive windows count once.
    events = predictions.where("hp OR predicted_hp").select(
        "airport", "trajectory_id", F.explode(F.array(
            F.struct(F.col("start_s").alias("second"), F.lit(1).alias("sign")),
            F.struct((F.col("stop_s") + 1).alias("second"), F.lit(-1).alias("sign")),
        )).alias("event"), "hp", "predicted_hp",
    ).select("airport", "trajectory_id", "event.*", "hp", "predicted_hp")
    changes = events.groupBy("airport", "trajectory_id", "second").agg(
        F.sum(F.when(F.col("hp"), F.col("sign")).otherwise(0)).alias("reference_delta"),
        F.sum(F.when(F.col("predicted_hp"), F.col("sign")).otherwise(0)).alias("prediction_delta"),
    )
    order = Window.partitionBy("airport", "trajectory_id").orderBy("second")
    running = order.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    segments = changes.withColumn("reference_on", F.sum("reference_delta").over(running) > 0).withColumn(
        "prediction_on", F.sum("prediction_delta").over(running) > 0,
    ).withColumn("duration_s", F.coalesce(F.lead("second").over(order) - F.col("second"), F.lit(0)))
    return segments.groupBy("airport").agg(
        F.sum(F.when(F.col("reference_on") & F.col("prediction_on"), F.col("duration_s")).otherwise(0))
        .alias("intersection_seconds"),
        F.sum(F.when(F.col("reference_on") | F.col("prediction_on"), F.col("duration_s")).otherwise(0))
        .alias("union_seconds"),
    )


def evaluate(predictions):
    hp, pred = F.col("hp"), F.col("predicted_hp")
    metrics = predictions.groupBy("airport").agg(
        F.count("*").alias("windows"), F.countDistinct("trajectory_id").alias("flights"),
        F.count(F.when(hp, 1)).alias("positive_windows"),
        F.countDistinct(F.when(hp, F.col("trajectory_id"))).alias("positive_flights"),
        F.count(F.when(~F.col("sufficient_points"), 1)).alias("insufficient_windows"),
        F.count(F.when(hp & ~F.col("sufficient_points"), 1)).alias("insufficient_positive_windows"),
        F.count(F.when(hp & pred, 1)).alias("tp"), F.count(F.when(~hp & pred, 1)).alias("fp"),
        F.count(F.when(hp & ~pred, 1)).alias("fn"), F.count(F.when(~hp & ~pred, 1)).alias("tn"),
    ).join(temporal_iou(predictions), "airport", "left").fillna(0, subset=["intersection_seconds", "union_seconds"])
    tp, fp, fn = F.col("tp"), F.col("fp"), F.col("fn")
    return metrics.withColumn("precision", ratio(tp, tp + fp)).withColumn(
        "recall", ratio(tp, tp + fn),
    ).withColumn("f1", ratio(2 * tp, 2 * tp + fp + fn)).withColumn(
        "temporal_micro_iou", ratio(F.col("intersection_seconds"), F.col("union_seconds")),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--output", required=True, help="Use a new HDFS/local directory for each run.")
    parser.add_argument("--airport", action="append", type=str.upper, help="Evaluate only the named airport(s).")
    parser.add_argument("--sample-seconds", type=int, default=5)
    parser.add_argument("--max-gap-seconds", type=int, default=15)
    parser.add_argument("--min-coverage", type=float, default=0.80)
    parser.add_argument("--min-turn-deg", type=float, default=240)
    parser.add_argument("--min-direction-consistency", type=float, default=0.75)
    args = parser.parse_args()
    if not 1 <= args.sample_seconds <= min(args.max_gap_seconds, 120):
        parser.error("Require 1 <= --sample-seconds <= min(--max-gap-seconds, 120).")
    if not (0 < args.min_coverage <= 1 and 0 < args.min_direction_consistency <= 1 and args.min_turn_deg > 0):
        parser.error("Coverage and consistency must be in (0, 1]; turn threshold must be positive.")
    spark = SparkSession.builder.appName("ADSB holding heading baseline").config(
        "spark.sql.session.timeZone", "UTC",
    ).getOrCreate()
    try:
        print(f"ADSB_SPARK_APPLICATION_ID={spark.sparkContext.applicationId}", flush=True)
        prepared, output = args.prepared.rstrip("/"), args.output.rstrip("/")
        windows = spark.read.parquet(f"{prepared}/windows")
        points = spark.read.parquet(f"{prepared}/points")
        if args.airport:
            windows = windows.where(F.col("airport").isin(args.airport))
            points = points.where(F.col("airport").isin(args.airport))
        present = {row.airport for row in windows.select("airport").distinct().collect()}
        missing = set(args.airport or ()) - present
        if missing:
            raise ValueError(f"No aligned windows for: {', '.join(sorted(missing))}.")
        if not present:
            raise ValueError("No aligned windows for the selected airports.")
        score(windows, points, args).write.partitionBy("airport").parquet(f"{output}/predictions")
        predictions = spark.read.parquet(f"{output}/predictions")
        metrics = evaluate(predictions)
        for key in ("sample_seconds", "max_gap_seconds", "min_coverage", "min_turn_deg", "min_direction_consistency"):
            metrics = metrics.withColumn(key, F.lit(getattr(args, key)))
        metrics.write.option("ignoreNullFields", "false").json(f"{output}/metrics")
        metrics.select("airport", "windows", "positive_windows", "insufficient_windows", "tp", "fp", "fn",
                       "precision", "recall", "f1", "temporal_micro_iou").orderBy("airport").show(truncate=False)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
