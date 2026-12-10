#!/bin/bash
# Repeat generate + pipeline over seeds.
#   sample/runs/seed_<n>/{data,out}           VOC_SIGNAL=1 (main), run_sample.py + run_integration.py
#   sample/runs_signal<k>/seed_<n>/{data,out} controls (VOC_SIGNAL=0 negative, 2 positive), run_integration.py only
# Override with SEEDS="1 2 3" and CONTROLS="0 2" (CONTROLS="" skips the controls).
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
for s in ${SEEDS:-1 2 3 4 5 6 7 8 9 10}; do
  d=sample/runs/seed_$s
  SEED=$s SAMPLE_DATA=$d/data $PY sample/generate_sample_data.py
  SAMPLE_DATA=$d/data SAMPLE_OUT=$d/out $PY sample/run_sample.py > /dev/null 2>&1 && echo "seed $s sample ok" || echo "seed $s sample FAILED"
  SEED=$s SAMPLE_DATA=$d/data SAMPLE_OUT=$d/out $PY sample/run_integration.py 2>/dev/null | grep '^seed' || echo "seed $s integration FAILED"
  for k in ${CONTROLS-0 2}; do
    d=sample/runs_signal$k/seed_$s
    SEED=$s VOC_SIGNAL=$k SAMPLE_DATA=$d/data $PY sample/generate_sample_data.py > /dev/null
    SEED=$s VOC_SIGNAL=$k SAMPLE_DATA=$d/data SAMPLE_OUT=$d/out $PY sample/run_integration.py 2>/dev/null | grep '^seed' || echo "seed $s signal $k FAILED"
  done
done
