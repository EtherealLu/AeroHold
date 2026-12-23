"""Read validation thresholds and check that retrieval settings are usable."""
import csv
import math
import os
from pathlib import Path


def threshold_bin(value):
    threshold = float(value)
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(f"Invalid classification threshold: {value}")
    cut = round(threshold * 100)
    if not math.isclose(threshold, cut / 100, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Threshold must use 0.01 increments: {value}")
    return cut


def validation_threshold(run_variable, model, original_cut):
    run = os.environ.get(run_variable)
    if not run:
        return original_cut
    path = Path("outputs") / run / "validation_metrics.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["model"] == model]
    if len(rows) != 1:
        raise ValueError(f"Expected one validation threshold for {model} in {path}")
    return threshold_bin(rows[0]["threshold"])


def retrieval_parameters(config, max_neighbors=15):
    k = config["k"]
    alpha, radius = float(config["alpha"]), float(config["radius"])
    if type(k) is not int or not 1 <= k <= max_neighbors:
        raise ValueError(f"Invalid number of neighbors: {k}")
    if not (0 <= alpha <= 1 and 0 <= radius <= 1):
        raise ValueError(f"Invalid retrieval settings: alpha={alpha}, radius={radius}")
    return k, alpha, radius
