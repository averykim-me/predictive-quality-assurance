"""Import this before numpy in every experiment that runs worlds in parallel. It makes src/ importable and limits each process to one
thread, because the work is already spread over processes."""

import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
