# 核对扩展性实验的执行记录和批次耗时，区分资源配置与实际完成的任务。

import sys
import json
from pathlib import Path
from collections import defaultdict

import pandas as pd

p = Path(sys.argv[1])

for name in ["cores-1", "cores-2"]:
    tasks = defaultdict(list)
    stages = defaultdict(lambda: defaultdict(list))
    executors = {}

    for file in (p/name/"events").rglob("*"):
        if not file.is_file() or file.name.startswith("."):
            continue

        with file.open() as f:
            for line in f:
                e = json.loads(line)
                event = e.get("Event")

                if event == "SparkListenerExecutorAdded":
                    info = e["Executor Info"]
                    executors[e["Executor ID"]] = (
                        info["Host"], info["Total Cores"]
                    )

                if event != "SparkListenerTaskEnd":
                    continue

                reason = e.get("Task End Reason", {})

                if reason.get("Reason") != "Success":
                    continue

                t = e["Task Info"]
                host = t["Host"]
                start = t["Launch Time"]
                stop = t["Finish Time"]

                tasks[host].append((start,stop))

                stage = (
                    e["Stage ID"],
                    e["Stage Attempt ID"]
                )

                stages[stage][host].append((start,stop))

    simultaneous = []

    for stage, hosts in stages.items():
        names = list(hosts)

        for i,a in enumerate(names):
            for b in names[i+1:]:
                for x,y in hosts[a]:
                    if any(
                        max(x,u)<min(y,v)
                        for u,v in hosts[b]
                    ):
                        simultaneous.append(stage)
                        break

    simultaneous = sorted(set(simultaneous))

    print("\nConfiguration:", name)
    print("Executors:", executors)

    for host, intervals in tasks.items():
        seconds = sum(
            end-start for start,end in intervals
        )/1000

        print("Host:",host,
              "Successful tasks:",len(intervals),
              "Task seconds:",round(seconds,3))

    print("Active worker hosts:",len(tasks))
    print("Cross-host concurrent stages:",len(simultaneous))
    print("Stage IDs:",simultaneous)

    if name == "cores-2":
        assert len(tasks)==2
        assert simultaneous, "No cross-host task concurrency"

    if name == "cores-1":
        assert len(tasks)==1

a = pd.read_parquet(p/"cores-1/features")
b = pd.read_parquet(p/"cores-2/features")

keys = ["airport","window_id"]

assert not a.duplicated(keys).any()
assert not b.duplicated(keys).any()

a = a.sort_values(keys).reset_index(drop=True)
b = b.sort_values(keys).reset_index(drop=True)

pd.testing.assert_frame_equal(
    a,b,
    check_dtype=False,
    check_categorical=False,
    check_exact=False,
    rtol=1e-7,
    atol=1e-8
)

print("\nWindows compared:",len(a))
print("Feature columns compared:",len(a.columns))
print("Single-core / dual-node equivalence: PASS")

r = pd.read_csv(p/"benchmark.csv")
print(r.round(3).to_string(index=False))

t = r.set_index("cores").elapsed_seconds
print("Speedup:",round(t[1]/t[2],4))
print("Dual-node execution audit: PASS")
