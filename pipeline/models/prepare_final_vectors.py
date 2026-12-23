# 用训练阶段保存的缩放参数转换最终评价样本，保证查询向量与案例库使用同一坐标系。

import os
import sys
import numpy as np
import pyarrow.dataset as ds
from pathlib import Path

root = Path(sys.argv[1])
ref = Path(os.environ.get("ADSB_RETRIEVAL_DIR", "outputs/retrieval-egll-20261129T143237Z"))

scaler = np.load(ref / "vector_scaler.npz")
cols = scaler["columns"].tolist()
mean = scaler["mean"]
std = scaler["std"]

for name, expected, positives in [
    ("egll_test", 53922, 6948),
    ("eglc_transfer", 35180, 75)
]:
    df = ds.dataset(
        root / "evaluation-input" / name,
        format="parquet"
    ).to_table().to_pandas()

    assert len(df) > 0 and df.window_id.is_unique
    if os.environ.get("ADSB_LEGACY_CHECKS") == "1":
        assert len(df) == expected
        assert df.label.sum() == positives

    x = df[cols].to_numpy(dtype=np.float64)
    complete = np.isfinite(x).all(axis=1)

    assert np.array_equal(
        complete, df.complete.to_numpy(dtype=bool)
    )

    x[complete] = (x[complete] - mean) / std
    x[~complete] = np.nan

    data = {
        "vectors": x.astype(np.float32),
        "complete": complete,
        "window_id": df.window_id.to_numpy(dtype=str),
        "flight": df.trajectory_id.to_numpy(dtype=str),
        "airport": df.airport.to_numpy(dtype=str),
        "label": df.label.to_numpy(dtype=np.int8),
        "base_lo": df.base_lo.to_numpy(dtype=np.int64),
        "base_hi": df.base_hi.to_numpy(dtype=np.int64),
        "rule_prediction": df.rule_prediction.to_numpy(dtype=np.int8)
    }

    for c in [
        "lr_base_score", "lr_multi_score",
        "quality_score", "hnm_score", "score"
    ]:
        data[c] = df[c].to_numpy(dtype=np.float64)
        assert np.isfinite(data[c]).all()

    np.savez_compressed(root / f"{name}_vectors.npz", **data)

    print(name, x.shape, "Complete:", complete.sum())

print("FINAL_VECTOR_SUCCESS")
