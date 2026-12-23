# 将多机场参考向量写入 HNSW 索引。查询返回的向量编号用于回查参考集中的航班和标签。

import os
import sys
import time
import numpy as np
from pathlib import Path
from pymilvus import MilvusClient, DataType
LEGACY = os.environ.get("ADSB_LEGACY_CHECKS") == "1"

root = Path(sys.argv[1])
ref = np.load(root / "reference_vectors.npz")
val = np.load(root / "validation_vectors.npz")

x = ref["vectors"]
labels = ref["label"]
flights = ref["flight"]
windows = ref["window_id"]

assert x.ndim == 2 and x.shape[1] == 9 and len(x) > 0
if LEGACY: assert len(x) == 199826
assert np.isfinite(x).all()
assert len(set(zip(ref["airport"], windows))) == len(x)
assert not set(flights) & set(val["flight"])

db = root / "multisource_hnsw.db"

assert not db.exists(), f"Database already exists: {db}"

client = MilvusClient(str(db))
name = "multisource_reference"

try:
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field(
        "id", DataType.INT64, is_primary=True
    )
    schema.add_field(
        "vector", DataType.FLOAT_VECTOR, dim=9
    )
    schema.add_field(
        "flight", DataType.VARCHAR, max_length=256
    )
    schema.add_field(
        "window_id", DataType.VARCHAR, max_length=256
    )
    schema.add_field(
        "label", DataType.INT64
    )

    client.create_collection(
        collection_name=name,
        schema=schema
    )

    start = time.perf_counter()

    for lo in range(0, len(x), 2000):
        hi = min(lo + 2000, len(x))

        data = [
            {
                "id": i,
                "vector": x[i].tolist(),
                "flight": str(flights[i]),
                "window_id": str(windows[i]),
                "label": int(labels[i])
            }
            for i in range(lo, hi)
        ]

        client.insert(
            collection_name=name,
            data=data
        )

        if hi % 20000 == 0 or hi == len(x):
            print(f"Inserted: {hi}/{len(x)}", flush=True)

    client.flush(collection_name=name)

    print("Insert seconds:",
          round(time.perf_counter()-start, 3))

    params = client.prepare_index_params()

    params.add_index(
        field_name="vector",
        index_name="vector",
        index_type="HNSW",
        metric_type="L2",
        params={"M":16, "efConstruction":128}
    )

    start = time.perf_counter()

    client.create_index(
        collection_name=name,
        index_params=params
    )

    client.load_collection(collection_name=name)

    print("Index seconds:",
          round(time.perf_counter()-start, 3))

    stats = client.get_collection_stats(name)
    info = client.describe_index(name, "vector")

    print("Collection:", stats)
    print("Index:", info)

    assert int(stats["row_count"]) == len(x)

    complete = np.flatnonzero(val["complete"])

    order = np.argsort(
        np.abs(val["score"][complete] - 0.42)
    )

    queries = complete[order[:16]]

    results = client.search(
        collection_name=name,
        data=val["vectors"][queries].tolist(),
        limit=128,
        search_params={
            "metric_type":"L2",
            "params":{"ef":256}
        },
        output_fields=["flight","label","window_id"]
    )

    assert len(results) == 16

    counts = []

    for hits in results:
        unique = {}

        for hit in hits:
            entity = hit["entity"]
            flight = entity["flight"]

            if flight not in unique:
                unique[flight] = hit

        counts.append(len(unique))

    assert min(counts) >= 15

    print("Probe queries:", len(results))
    print("Minimum distinct neighbor flights:", min(counts))
    print("Database:", db)
    print("MULTISOURCE_HNSW_INDEX_SUCCESS")

finally:
    client.close()
