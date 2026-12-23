# 生成自适应时序连接的特征计算脚本。修改生成逻辑后需重新核对固定桶与自适应桶的输出。

from pathlib import Path

s = Path("geometry_features_batch.py").read_text()

changes = [
    (
        "def extract(windows, points):",
        "def extract(windows, points, widths):"
    ),
    (
        'F.floor(F.col("point_s") / BUCKET)',
        'F.floor(F.col("point_s") / F.col("bucket_s"))'
    ),
    (
        '"bucket", F.floor(F.col("point_s")',
        '"bucket", F.floor(F.col("point_s")'
    ),
    (
        '*FLIGHT, "p.*"\n    ).withColumn(',
        '*FLIGHT, "p.*"\n    ).join(F.broadcast(widths), FLIGHT).withColumn('
    ),
    (
        'indexed = windows.withColumn(',
        'indexed = windows.join(F.broadcast(widths), FLIGHT).withColumn('
    ),
    (
        'F.floor(F.col("context_lo") / BUCKET)',
        'F.floor(F.col("context_lo") / F.col("bucket_s"))'
    ),
    (
        'F.floor(F.col("context_hi") / BUCKET)',
        'F.floor(F.col("context_hi") / F.col("bucket_s"))'
    ),
    (
        'sampled, FLIGHT + ["bucket"]',
        'sampled, FLIGHT + ["bucket", "bucket_s"]'
    )
]

for old, new in changes:
    assert old in s, old
    s = s.replace(old, new, 1)

Path("geometry_features_adaptive.py").write_text(s)
print("ADAPTIVE_GEOMETRY_BUILD_SUCCESS")
