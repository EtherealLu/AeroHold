# 沿 SQL 执行、作业和阶段的关联归集任务指标，按执行范围比较 Shuffle 开销。

import json
import re
import csv
from pathlib import Path
from collections import defaultdict
from statistics import median

root = max(Path("outputs").glob("egll-adaptive-full-*"))
files = list((root / "spark-events").glob("app-*"))

assert len(files) == 1

executions = {}
parents = {}
jobs = []
tasks = defaultdict(dict)
completed = {}

with files[0].open() as f:
    for line in f:
        e = json.loads(line)
        kind = e["Event"]

        if kind.endswith("SparkListenerSQLExecutionStart"):
            eid = e["executionId"]
            parents[eid] = e.get("rootExecutionId", eid)

            plan = e.get("physicalPlanDescription", "")
            blocks = re.split(r"(?m)^(?=\(\d+\)\s)", plan)
            match = None

            for block in blocks:
                if re.match(
                    r"\(\d+\)\s+(?:Execute\s+)?InsertIntoHadoopFsRelationCommand",
                    block
                ):
                    match = re.search(
                        r"/(benchmark-fixed|plans|features)/batch=(\d+)",
                        block
                    )
                    if match:
                        break

            if match:
                executions[eid] = (
                    match[1], int(match[2])
                )

        elif kind == "SparkListenerJobStart":
            props = e.get("Properties") or {}
            eid = props.get("spark.sql.execution.id")
            if eid is not None:
                jobs.append((int(eid), e["Stage IDs"]))

        elif kind == "SparkListenerStageCompleted":
            stage = e["Stage Info"]
            if not stage.get("Failure Reason"):
                completed[stage["Stage ID"]] = stage["Stage Attempt ID"]

        elif kind == "SparkListenerTaskEnd":
            if e.get("Task End Reason", {}).get("Reason") != "Success":
                continue

            m = e.get("Task Metrics") or {}
            r = m.get("Shuffle Read Metrics") or {}
            w = m.get("Shuffle Write Metrics") or {}

            key = (e["Stage ID"], e["Stage Attempt ID"])
            idx = e["Task Info"]["Index"]

            tasks[key][idx] = (
                r.get("Remote Bytes Read", 0)
                + r.get("Local Bytes Read", 0),
                w.get("Shuffle Bytes Written", 0)
            )

stages = defaultdict(set)

for eid, ids in jobs:
    group = executions.get(eid)
    if group is None:
        group = executions.get(parents.get(eid))

    if group is not None:
        stages[group].update(ids)

owners = defaultdict(set)

for group, ids in stages.items():
    for sid in ids:
        owners[sid].add(group)

expected = {
    (phase, batch)
    for batch in [0, 16, 32, 48]
    for phase in ["benchmark-fixed", "plans", "features"]
}

missing = expected - set(stages)

if missing:
    print("Missing phases:", sorted(missing))
    raise SystemExit(1)

results = []

for batch in [0, 16, 32, 48]:
    for phase in ["benchmark-fixed", "plans", "features"]:
        group = (phase, batch)

        if not stages[group]:
            print("Unmapped:", batch, phase)
            continue

        read = write = count = shared = 0
        largest = []

        for sid in stages[group]:
            if len(owners[sid]) > 1:
                shared += 1
                continue

            attempt = completed.get(sid)
            if attempt is None:
                continue

            rows = list(tasks[sid, attempt].values())
            count += len(rows)

            values = [r[0] for r in rows]
            read += sum(values)
            write += sum(r[1] for r in rows)

            if len(values) > 1 and sum(values) > sum(largest):
                largest = values

        mid = median(largest) if largest else 0
        peak = max(largest, default=0)

        results.append([
            batch, phase, count,
            round(read / 1048576, 3),
            round(write / 1048576, 3),
            round(peak / 1048576, 3),
            round(mid / 1048576, 3),
            shared
        ])

headers = [
    "batch", "phase", "tasks", "read_MiB",
    "write_MiB", "max_partition_MiB",
    "median_partition_MiB", "shared_stages"
]

with (root / "shuffle_comparison_v2.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(results)

print("Mapped write phases:", len(stages))
print(" | ".join(headers))

for row in results:
    print(" | ".join(map(str, row)))
