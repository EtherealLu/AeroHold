"""Inspect a Spark event log, or check task overlap during the two RF fits."""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def events(path):
    with path.open("rb") as f:
        for line in f:
            try:
                yield json.loads(line)
            except (ValueError, UnicodeError):
                if path.name.endswith(".inprogress") and not line.endswith(b"\n"):
                    print("Last record is still being written")
                    break
                raise


def inspect(records, run=None):
    jobs, submitted, running = {}, {}, {}
    ended, completed = set(), set()
    tasks = defaultdict(list)
    failed = Counter()
    app, finished, last = None, False, None
    for e in records:
        event = e["Event"]
        if event == "SparkListenerApplicationStart":
            app = e["App ID"]
        elif event == "SparkListenerApplicationEnd":
            finished = True
        elif event == "SparkListenerJobStart":
            jobs[e["Job ID"]] = ((e.get("Properties") or {}).get("spark.jobGroup.id"),
                                 e["Stage IDs"])
        elif event == "SparkListenerJobEnd":
            jid = e["Job ID"]
            ended.add(jid)
            if e["Job Result"]["Result"] != "JobSucceeded":
                jobs.pop(jid, None)
        elif event in {"SparkListenerStageSubmitted", "SparkListenerStageCompleted"}:
            s = e["Stage Info"]
            key = s["Stage ID"], s["Stage Attempt ID"]
            if event == "SparkListenerStageSubmitted":
                group = (e.get("Properties") or {}).get("spark.jobGroup.id")
                owners = [j for j, (g, ids) in jobs.items() if j not in ended
                          and key[0] in ids and (group is None or group == g)]
                if len(owners) == 1:
                    submitted[key] = owners[0]
                last = (key, s.get("Stage Name"), s.get("Number of Tasks"))
            elif not s.get("Failure Reason"):
                completed.add(key)
        elif event in {"SparkListenerTaskStart", "SparkListenerTaskEnd"}:
            t = e["Task Info"]
            key = e["Stage ID"], e["Stage Attempt ID"]
            if event == "SparkListenerTaskStart":
                running[t["Task ID"]] = (key, t["Host"], t["Index"], t["Launch Time"])
            else:
                running.pop(t["Task ID"], None)
                reason = e["Task End Reason"]["Reason"]
                if reason == "Success" and not t.get("Failed") and not t.get("Killed"):
                    tasks[key].append(t)
                else:
                    failed[key, t["Host"], reason] += 1

    print("Application", app, "ended", finished, "last submitted stage", last)
    print("Successful task attempts", sum(map(len, tasks.values())), "other endings", dict(failed))
    print("Unfinished tasks in log", len(running), list(running.items())[:8])
    if run is None:
        return True
    passed = bool(app and finished and not running)
    for model in ("Multi-RF", "Balanced-RF"):
        group = f"{run}:fit:{model}"
        counts = Counter()
        best, evidence = 0, None
        for key, jid in submitted.items():
            if key not in completed or jid not in ended or jobs.get(jid, (None,))[0] != group:
                continue
            by_host = defaultdict(list)
            for t in tasks[key]:
                counts[t["Host"]] += 1
                by_host[t["Host"]].append(t)
            for a in by_host["master"]:
                for b in by_host["slave01"]:
                    if a["Index"] == b["Index"] or a["Executor ID"] == b["Executor ID"]:
                        continue
                    start = max(a["Launch Time"], b["Launch Time"])
                    end = min(a["Finish Time"], b["Finish Time"])
                    if end - start > best:
                        best = end - start
                        evidence = dict(job=jid, stage_attempt=key, overlap_ms=best,
                                        interval_ms=[start, end], task_ids=[a["Task ID"], b["Task ID"]],
                                        indices=[a["Index"], b["Index"]],
                                        executors=[a["Executor ID"], b["Executor ID"]])
        print(group, "successful tasks", dict(counts), "longest overlapping pair", evidence)
        passed = passed and best > 0
    return passed


if __name__ == "__main__":
    path = Path(sys.argv[1])
    print(path, path.stat().st_size, "bytes")
    run = sys.argv[2] if len(sys.argv) == 3 else None
    ok = inspect(events(path), run)
    if run and (not ok or path.name.endswith(".inprogress")):
        sys.exit("Insufficient evidence for two concurrent hosts in both fits")
