"""WORLDS: run an experiment on fewer synthetic worlds for a quick check. Scale k needs at least k worlds to build one dataset."""

import os


def n_worlds(default, scales=(1,), minimum=None):
    """Number of worlds to simulate. Too few for any dataset is an error before the work starts, not a crash after it. Scales that do not
    fit are named, because the script leaves them out of its result files."""
    raw = os.environ.get("WORLDS") or str(default)
    minimum = minimum or min(scales)
    if not raw.isdigit() or int(raw) < minimum:
        raise SystemExit(
            f"WORLDS={raw} does not work here: this script needs a whole number of at least {minimum}. Without WORLDS it uses {default}."
        )
    n = int(raw)
    left = [k for k in sorted(scales) if k > n]
    if left:
        print(
            f"WORLDS={n}: skipping scale {', '.join(f'{k}x' for k in left)}, which needs at least as many worlds.",
            flush=True,
        )
    return n
