#!/bin/bash
# 大屏依赖 echarts，仓库未入库，运行前执行本脚本下载到 viz/public/
set -e
DST="$(dirname "$0")/../viz/public/echarts.min.js"
URL="https://cdn.jsdelivr.net/npm/echarts@5.5.0/dist/echarts.min.js"
curl -fsSL "$URL" -o "$DST"
echo "saved $DST"
