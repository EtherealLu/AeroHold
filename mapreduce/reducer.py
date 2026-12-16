#!/usr/bin/env python3
"""Reduce（兼 Combiner）：对 (airport, label) 的计数求和。"""
import sys

last_key = None
total = 0


def emit(key, count):
    print(f"{key}\t{count}")


for line in sys.stdin:
    key, _, value = line.rstrip("\n").rpartition("\t")
    if not key:
        continue
    try:
        n = int(value)
    except ValueError:
        continue
    if key == last_key:
        total += n
    else:
        if last_key is not None:
            emit(last_key, total)
        last_key = key
        total = n

if last_key is not None:
    emit(last_key, total)
