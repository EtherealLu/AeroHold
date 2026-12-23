"""Check the output and identify successful Spark tasks for the count job."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys


def check(root):
    actual = (root / "counts.tsv").read_text().splitlines()
    expected = Path("expected.tsv").read_text().splitlines()
    if sorted(actual) != sorted(expected) or sum(int(x.split("\t")[2]) for x in actual) != 784177:
        raise ValueError("Counts differ from the label source")
    print("HDFS output verified: 784177 records in 8 groups")
    files = list((root / "events").glob("app-*"))
    if len(files) != 1 or files[0].name.endswith(".inprogress"):
        raise ValueError("Expected one completed event log")
    with files[0].open(encoding="utf8") as f:
        events = [json.loads(line) for line in f]
    def entries(kind):
        return [e for e in events if e["Event"] == "SparkListener" + kind]
    print("Application", entries("ApplicationStart")[0]["App ID"])
    started = {e["Job ID"]:e for e in entries("JobStart")
               if (e.get("Properties") or {}).get("spark.jobGroup.id") == "label-count"}
    jobs = {e["Job ID"]:e for e in entries("JobEnd")
            if e["Job ID"] in started and e["Job Result"]["Result"] == "JobSucceeded"}
    if not jobs or not entries("ApplicationEnd"):
        raise ValueError("No completed label-count job")
    stages = {}
    for e in entries("StageCompleted"):
        s = e["Stage Info"]
        for j in jobs:
            if (s["Stage ID"] in started[j]["Stage IDs"] and not s.get("Failure Reason")
                    and started[j]["Submission Time"] <= s["Submission Time"]
                    <= s["Completion Time"] <= jobs[j]["Completion Time"]):
                stages[s["Stage ID"], s["Stage Attempt ID"]] = j
    rows = []
    seen = set()
    for t in entries("TaskEnd"):
        k = t["Stage ID"], t["Stage Attempt ID"]
        a = t["Task Info"]
        idx = k + (a["Index"],)
        if k not in stages or t["Task End Reason"]["Reason"] != "Success" or idx in seen:
            continue
        seen.add(idx)
        metrics = t["Task Metrics"]
        rows.append([stages[k], *k, a["Task ID"], a["Index"], t["Task Type"], a["Host"],
                     a["Launch Time"], a["Finish Time"], metrics["Input Metrics"]["Records Read"],
                     metrics["Shuffle Write Metrics"]["Shuffle Bytes Written"]])
    with (root / "tasks.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow("job stage attempt task index type host launch_ms finish_ms input_records shuffle_bytes".split())
        w.writerows(rows)
    hosts = set()
    overlap = 0
    for k in sorted(stages):
        group = [r for r in rows if tuple(r[1:3]) == k]
        if not group:
            continue
        counts = Counter(r[6] for r in group)
        ms = max([0] + [min(a[8], b[8])-max(a[7], b[7]) for a in group for b in group
                       if a[6] != b[6] and a[4] != b[4]])
        print("Stage", k, group[0][5], dict(counts), "overlap_ms", ms,
              "input_metric", sum(r[9] for r in group), "shuffle_bytes", sum(r[10] for r in group))
        if group[0][5] == "ShuffleMapTask":
            hosts.update(counts)
            overlap = max(overlap, ms)
    if not {"master", "slave01"} <= hosts or not overlap:
        sys.exit("Output matched. Concurrent Map tasks on both hosts not confirmed. Keep the log.")
    print("Concurrent Spark map tasks confirmed on master and slave01.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))