#!/usr/bin/env bash
# 仅在本地文件损坏或缺失时使用。
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../viz/public"
tmp=$(mktemp ./echarts.XXXXXX)
trap 'rm -f -- "$tmp"' EXIT
curl -fsSL https://cdn.jsdelivr.net/npm/echarts@5.6.0/dist/echarts.min.js -o "$tmp"
printf '%s  %s\n' bf4a223524e40b77c304bec67e1222cf551f14880cf42c69dc046558e11c07b1 "$tmp" | sha256sum -c -
mv -- "$tmp" echarts.min.js
