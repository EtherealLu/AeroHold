# 复用 LSH 实验保存的向量和行号建立 Milvus 集合，保证两种检索方法比较相同的对象。

import sys
import time
from pathlib import Path
from importlib.metadata import version

import numpy as np
from pymilvus import MilvusClient, DataType

out = Path("outputs/feature-analysis")
a = np.load(out / "lsh_index.npz", allow_pickle=False)

x = a["vectors"].astype(np.float32)
y = a["labels"]
flights = a["flights"]
ids = a["window_ids"]

_, groups = np.unique(flights, return_inverse=True)

assert x.shape == (24087, 9)
assert y.sum() == 75
assert np.isfinite(x).all()

path = out / (sys.argv[1] + ".db")
assert not path.exists()

client = MilvusClient(str(path.resolve()))
name = "trajectory_hnsw"

try:
    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False
    )

    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("airport", DataType.VARCHAR, max_length=8)
    schema.add_field("window_id", DataType.VARCHAR, max_length=512)
    schema.add_field("trajectory_id", DataType.VARCHAR, max_length=256)
    schema.add_field("flight_group", DataType.INT64)
    schema.add_field("holding", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=9)

    client.create_collection(
        collection_name=name,
        schema=schema
    )

    start = time.perf_counter()

    for lo in range(0, len(x), 1000):
        hi = min(lo + 1000, len(x))

        rows = [
            {
                "id": i,
                "airport": "EGLC",
                "window_id": str(ids[i]),
                "trajectory_id": str(flights[i]),
                "flight_group": int(groups[i]),
                "holding": int(y[i]),
                "vector": x[i].tolist()
            }
            for i in range(lo, hi)
        ]

        client.insert(collection_name=name, data=rows)

    client.flush(collection_name=name)

    print("Insert seconds:", round(time.perf_counter() - start, 3))

    indexes = client.prepare_index_params()

    indexes.add_index(
        field_name="vector",
        index_name="hnsw_l2",
        index_type="HNSW",
        metric_type="L2",
        params={"M": 16, "efConstruction": 128}
    )

    start = time.perf_counter()

    client.create_index(
        collection_name=name,
        index_params=indexes
    )

    client.load_collection(collection_name=name)

    print("Index and load seconds:", round(time.perf_counter() - start, 3))
    print("Milvus Lite:", version("milvus-lite"))
    print("PyMilvus:", version("pymilvus"))
    print("Collection:", name)
    print("Statistics:", client.get_collection_stats(name))
    print("Index:", client.describe_index(name, "hnsw_l2"))

    q = int(np.flatnonzero(y == 1)[0])

    hits = client.search(
        collection_name=name,
        data=[x[q].tolist()],
        anns_field="vector",
        filter=f'flight_group != {int(groups[q])}',
        limit=10,
        search_params={
            "metric_type": "L2",
            "params": {"ef": 64}
        },
        output_fields=[
            "trajectory_id", "window_id", "holding"
        ]
    )[0]

    assert len(hits) == 10
    assert all(
        groups[int(h["id"])] != groups[q]
        for h in hits
    )

    print("\nQuery:", ids[q])
    print(f"{'Rank':5} {'Flight':22} {'Distance':12} {'Holding'}")

    for rank, hit in enumerate(hits, 1):
        e = hit["entity"]
        print(
            f'{rank:5d} {e["trajectory_id"]:22s} '
            f'{hit["distance"]:12.6f} {e["holding"]}'
        )

    print("\nMILVUS_VECTOR_DATABASE_SUCCESS")

finally:
    client.close()
