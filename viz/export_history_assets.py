"""Export spatial and peak result tables from one completed historical run."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import pandas as pd


def export(run):
    with (run / "egll_event_summary.json").open(encoding="utf-8") as file:
        summary = json.load(file)
    if not (run / "egll_events.sqlite").is_file():
        raise ValueError("历史结果目录缺少同批次 egll_events.sqlite")
    tables = ["spatial_grid", "region_cells", "region_summary", "region_periodic",
              "spatial_hour_of_day", "peak_tracks", "peak_snapshot"]
    source = run / "service-input"
    if not all((source / name).exists() for name in tables):
        missing = [name for name in tables if not (source / name).exists()]
        raise ValueError("当前批次缺少 " + ", ".join(missing))

    with tempfile.TemporaryDirectory(dir=run, prefix=".export-history-") as directory:
        staged = Path(directory)
        for name in tables:
            frame = pd.read_parquet(source / name)
            if name == "peak_tracks":
                frame = frame.sort_values(["event_id", "point_s"])
                if frame.event_id.nunique() != summary["peak_concurrent"]:
                    raise ValueError("峰值航迹与本批摘要不一致")
            elif name == "peak_snapshot" and len(frame) != summary["peak_concurrent"]:
                raise ValueError("峰值快照与本批摘要不一致")
            frame.to_json(staged / f"{name}.json", orient="records",
                          force_ascii=False, double_precision=10)
        destination = run / "operations-assets"
        destination.mkdir(exist_ok=True)
        for result in staged.iterdir():
            os.replace(result, destination / result.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    export(parser.parse_args().run.resolve())
