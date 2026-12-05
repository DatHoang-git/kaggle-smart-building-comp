#!/usr/bin/env bash
# usage: ./make_workdir.sh <experiment_dir> <target_dir>
# Gom common/*.py + file .py/.sh của một nhánh vào một thư mục phẳng để chạy.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP="${1:?experiment dir, ví dụ experiments/05_large_buildings_zone_policy}"
OUT="${2:?target dir}"
mkdir -p "$OUT"
cp "$HERE"/common/*.py "$OUT"/
cp "$HERE/$EXP"/*.py "$OUT"/ 2>/dev/null || true
cp "$HERE/$EXP"/*.sh "$OUT"/ 2>/dev/null || true
echo "Đã tạo $OUT. Chạy từ trong thư mục này (các đường dẫn tương đối './')."
