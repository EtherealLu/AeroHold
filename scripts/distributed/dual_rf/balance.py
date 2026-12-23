"""Check RF partition placement from raw Spark 3.5 event logs."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

def check(path, run, rows, dest):
    models = ["Multi-RF", "Balanced-RF"]
    groups = {f"{run}:fit:{m}": m for m in models}
    jobs, success, stages, done = {}, set(), {}, set()
    by_stage = defaultdict(list)
    app, ended = None, False
    with path.open(encoding="utf8") as f:
        for line in f:
            e = json.loads(line)
            kind = e["Event"]
            if kind == "SparkListenerApplicationStart":
                app = e["App ID"]
            if kind == "SparkListenerApplicationEnd":
                ended = True
            if kind == "SparkListenerJobStart":
                g = (e.get("Properties") or {}).get("spark.jobGroup.id")
                if g in groups:
                    jobs[e["Job ID"]] = (g, e["Stage IDs"])
            if kind == "SparkListenerJobEnd" and e["Job Result"]["Result"] == "JobSucceeded":
                success.add(e["Job ID"])
            if kind in ("SparkListenerStageSubmitted", "SparkListenerStageCompleted"):
                st = e["Stage Info"]
                key = st["Stage ID"], st["Stage Attempt ID"]
                if kind == "SparkListenerStageCompleted":
                    if not st.get("Failure Reason"):
                        done.add(key)
                    continue
                g = (e.get("Properties") or {}).get("spark.jobGroup.id")
                if g not in groups or not st["Stage Name"].startswith("mapPartitions at RandomForest.scala:"):
                    continue
                ids = [j for j, (grp, sids) in jobs.items() if grp == g and key[0] in sids and j not in success]
                if len(ids) != 1:
                    raise ValueError(f"Ambiguous fit stage {key}")
                stages[key] = (groups[g], ids[0], st["Number of Tasks"])
            if kind == "SparkListenerTaskEnd" and e["Task End Reason"]["Reason"] == "Success":
                key = e["Stage ID"], e["Stage Attempt ID"]
                if key in stages:
                    info = e["Task Info"]
                    by_stage[key].append((info, e["Task Metrics"]["Input Metrics"]["Records Read"]))
    print("Spark application", app, "ended", ended)
    passed = bool(app and ended and not path.name.endswith(".inprogress"))
    with dest.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow("model job stage attempt task partition executor host locality launch_ms finish_ms records".split())
        for m in models:
            num = balanced = complete = 0
            for key, (model, job, nt) in stages.items():
                if model != m or key not in done or job not in success:
                    continue
                num += 1
                tasks = by_stage[key]
                hosts, n = Counter(), Counter()
                for t, records in tasks:
                    h = t["Host"]
                    hosts[h] += 1
                    n[h] += records
                    writer.writerow([m, job, *key, t["Task ID"], t["Index"], t["Executor ID"],
                                     h, t["Locality"], t["Launch Time"], t["Finish Time"], records])
                overlap = max((min(a["Finish Time"], b["Finish Time"])-max(a["Launch Time"], b["Launch Time"])
                               for a,_ in tasks for b,_ in tasks if a["Host"] != b["Host"]
                               and a["Executor ID"] != b["Executor ID"] and a["Index"] != b["Index"]),default=0)
                print(m, "stage", key[0], "tasks", dict(hosts), "records", dict(n), "overlap_ms", max(0,overlap))
                if nt==2 and hosts=={"master":1, "slave01":1} and overlap>0:
                    balanced += 1
                if sum(n.values()) == rows:
                    complete += 1
                    if not (0.45 <= n["master"]/rows <= 0.55):
                        passed = False
            print(m, "concurrent 1:1 stages", balanced, "/", num, "stages with full row counts", complete)
            passed &= num >= 1 and balanced == num and complete >= 1
    return passed

if __name__ == "__main__":
    if not check(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), Path(sys.argv[4])):
        sys.exit("Balance unconfirmed. Preserve the event log and models for review.")
