#!/bin/bash
# Repeat generate + pipeline over seeds and arms, JOBS runs at a time.
#   sample/runs/seed_<n>/{data,out}        main arm (VOC_SIGNAL=1): run_sample.py + run_integration.py
#   sample/runs_<arm>/seed_<n>/{data,out}  other arms: run_integration.py only
#     noise pure-noise control | no_instability VOC without a signal about h | signal2 positive control |
#     escape50, escape50_placebo missed bugs become VOC (VOC_SIGNAL=0)
# Arms of one seed share test cases; the signal arms also share all QA data, and so do the two escape arms
# and the noise and no_instability arms.
# Override with SEEDS="1 2 3", ARMS="main noise" and JOBS=2.
cd "$(dirname "$0")/.."
export PY=${PYTHON:-.venv/bin/python} OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
one() {
  s=$1 arm=$2 d=sample/runs_$2/seed_$1
  export SEED=$s VOC_SIGNAL=0 ESCAPE_RATE=0 ESCAPE_LINK=linked TEXT_COMPARE=0 VOC_SHUFFLE=0
  case $arm in
    main) d=sample/runs/seed_$s VOC_SIGNAL=1 TEXT_COMPARE=1 ;;
    noise) VOC_SHUFFLE=1 ;;
    no_instability) ;;
    signal*) VOC_SIGNAL=${arm#signal} ;;
    escape50) ESCAPE_RATE=0.5 ;;
    escape50_placebo) ESCAPE_RATE=0.5 ESCAPE_LINK=placebo ;;
    *) echo "unknown arm $arm"; return 1 ;;
  esac
  export SAMPLE_DATA=$d/data SAMPLE_OUT=$d/out
  mkdir -p "$d" && $PY sample/generate_sample_data.py > "$d/log.txt" 2>&1 || { echo "seed $s $arm generate FAILED"; return 1; }
  if [ "$arm" = main ]; then $PY sample/run_sample.py >> "$d/log.txt" 2>&1 || { echo "seed $s sample FAILED"; return 1; }; fi
  $PY sample/run_integration.py >> "$d/log.txt" 2>&1 && echo "$arm $(grep '^seed' "$d/log.txt")" || { echo "seed $s $arm integration FAILED"; return 1; }
}
export -f one
for s in ${SEEDS:-1 2 3 4 5 6 7 8 9 10}; do for a in ${ARMS:-main noise no_instability signal2 escape50 escape50_placebo}; do echo "$s $a"; done; done |
  xargs -P "${JOBS:-3}" -L 1 bash -c 'one $0 $1'
