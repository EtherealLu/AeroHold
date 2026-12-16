#!/usr/bin/env python3
"""Map：输入 airport<TAB>label，输出 (airport, label)<TAB>1。"""
import sys

for line in sys.stdin:
    parts = line.rstrip("\n").split("\t")
    if len(parts) < 2:
        continue
    airport, label = parts[0].strip(), parts[1].strip()
    if not airport:
        continue
    print(f"{airport}\t{label}\t1")
