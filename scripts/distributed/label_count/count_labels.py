"""Count the four airports' labeled windows using the Spark RDD API."""
import sys
from operator import add


def label_pair(line):
    airport, label = line.strip().split("\t")
    if airport not in ("egll", "eglc", "eidw", "lfpg") or label not in ("true", "false"):
        raise ValueError("Unexpected airport or label")
    return ((airport, label), 1)


def as_tsv(pair):
    (airport, label), n = pair
    return f"{airport}\t{label}\t{n}"


def main(src, dst):
    from pyspark import SparkContext

    sc = SparkContext(appName="AeroHold-LabelCount")
    try:
        sc.setLogLevel("WARN")
        print("Application", sc.applicationId, sc.master, flush=True)
        if not sc.master.startswith("spark://"):
            raise RuntimeError("Use the Spark Standalone cluster for this run")
        sc.setJobGroup("label-count", "Count windows by airport and label")
        lines = sc.textFile(src)
        print("Input", src, "partitions", lines.getNumPartitions(), flush=True)
        counts = lines.map(label_pair).reduceByKey(add, numPartitions=2)
        counts.map(as_tsv).saveAsTextFile(dst)
        print("Output", dst, flush=True)
    finally:
        sc.stop()


if __name__ == "__main__":
    main(*sys.argv[1:])