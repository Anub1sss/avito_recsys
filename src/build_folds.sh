#!/bin/bash
# Строит фолды 2..8 в два потока, затем дособирает пропущенные по одному.
cd "$(dirname "$0")"
D="$1"; W="$2"
PY=../.venv/bin/python
$PY folds.py "$D" "$W" 2,4,6,8 2>&1 | grep --line-buffered -v "covis:" &
sleep 90
$PY folds.py "$D" "$W" 3,5,7 2>&1 | grep --line-buffered -v "covis:" &
wait
for d in 2 3 4 5 6 7 8; do
  if [ ! -f "$W/lab_$d.parquet" ]; then echo "repair fold $d"; $PY folds.py "$D" "$W" $d 2>&1 | grep -v "covis:"; fi
done
ls "$W" | grep -c "^lab_"
