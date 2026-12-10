#!/bin/bash
# Repeat generate + pipeline over seeds; each seed in sample/runs/seed_<n>/{data,out}
cd "$(dirname "$0")/.."
for s in ${SEEDS:-1 2 3 4 5 6 7 8 9 10}; do
  d=sample/runs/seed_$s
  SEED=$s SAMPLE_DATA=$d/data ${PYTHON:-.venv/bin/python} sample/generate_sample_data.py
  SAMPLE_DATA=$d/data SAMPLE_OUT=$d/out ${PYTHON:-.venv/bin/python} sample/run_sample.py > /dev/null 2>&1 && echo "seed $s ok" || echo "seed $s FAILED"
done
