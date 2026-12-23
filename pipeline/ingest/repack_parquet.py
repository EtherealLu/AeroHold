# 调整 Parquet 文件的物理组织并校验重写结果，降低批处理读取大文件时的内存压力。

import sys
import time
from pathlib import Path
import pyarrow.parquet as pq

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
tmp = dst.with_suffix(".tmp.parquet")
batch_size = 262144

start = time.monotonic()
source = pq.ParquetFile(src)

expected = source.metadata.num_rows
written = 0

print(f"Source: {src.name}", flush=True)
print(f"Original rows: {expected:,}", flush=True)
print(f"Original row groups: {source.num_row_groups}", flush=True)

with pq.ParquetWriter(
    tmp,
    source.schema_arrow,
    compression="snappy"
) as writer:
    for batch in source.iter_batches(
        batch_size=batch_size,
        use_threads=False
    ):
        writer.write_batch(batch, row_group_size=batch_size)
        written += batch.num_rows
        print(f"Progress: {written:,}/{expected:,} "
              f"({written/expected:.1%})", flush=True)

result = pq.ParquetFile(tmp)

assert written == expected
assert result.metadata.num_rows == expected
assert result.schema_arrow.equals(
    source.schema_arrow, check_metadata=True
)
assert all(
    result.metadata.row_group(i).num_rows <= batch_size
    for i in range(result.num_row_groups)
)

groups = result.num_row_groups
tmp.replace(dst)

print(f"VALIDATED: {dst.name}", flush=True)
print(f"Rows: {written:,}", flush=True)
print(f"Row groups: {groups}", flush=True)
print(f"Elapsed: {time.monotonic()-start:.2f}s", flush=True)
