#!/usr/bin/env python3
"""把公开标注 Parquet 转成 TSV：每行 "airport<TAB>label"。

用法：python prepare_input.py data/hp_labels.parquet /tmp/labels.tsv
"""
import sys

import pyarrow.parquet as pq


def main():
    src, dst = sys.argv[1], sys.argv[2]
    table = pq.read_table(src, columns=["airport", "hp"])
    airports = table["airport"].to_pylist()
    labels = table["hp"].to_pylist()
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for a, h in zip(airports, labels):
            f.write(f"{a.lower()}\t{'true' if h else 'false'}\n")
    print(f"rows={len(airports)} -> {dst}")


if __name__ == "__main__":
    main()
