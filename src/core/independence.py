"""E11: are the synthetic worlds independent of each other, and the cells inside one world?

Worlds share the generator's parameters (base risk, launch dates, release calendar), so raw counts of two worlds are similar by
design. Independence is meant given those parameters: after removing the mean and spread of every feature x region x month over
worlds, nothing in one world may say anything about another.
"""

import numpy as np
from .simulate import PLACEBO_SEED

FIXED_SEEDS = {"sample data": [42], "E1-E4, E7": range(1, 11)}


def seed_sets(cfg):
    """Every world seed the experiments use, by experiment. A placebo world uses its own seed + PLACEBO_SEED."""
    rng = lambda c: range(c["first_seed"], c["first_seed"] + c["worlds"])
    own = dict(FIXED_SEEDS)
    own |= {
        n: rng(cfg[k])
        for n, k in [
            ("E5, E6", "power"),
            ("E8", "baseline"),
            ("E9", "launch_definition"),
            ("E10", "voc_timing"),
            ("E11", "independence"),
            ("E12", "calibration"),
        ]
    }
    own["E12c"] = rng(cfg["calibration"]["confirm"])
    own["E4b"], own["E4b, pipeline"] = (
        rng(cfg["priority"]["plan_check"]),
        rng(cfg["priority"]["plan_check"]["pipeline"]),
    )
    own["E4c"] = rng(cfg["priority"]["time_budget"])
    own["E5b"] = rng(cfg["power"]["null_checks"])
    return {**own, **{f"{n}, placebo": [s + PLACEBO_SEED for s in v] for n, v in own.items()}}


def standardize(x):
    """x: worlds x cells x months. Removes what all worlds share: the mean and spread of each cell-month."""
    s = x.std(0)
    live = s > 0
    return np.where(live, (x - x.mean(0)) / np.where(live, s, 1), 0.0)


def statistics(z, block=8):
    """z: standardized, the second half of the worlds being the placebo partners of the first half."""
    n = len(z)
    f = z.reshape(n, -1)
    f = f / np.linalg.norm(f, axis=1, keepdims=True)
    r = f @ f.T
    h = n // 2
    i = np.arange(h)
    up = np.triu_indices(n, 1)
    b = i // block
    same = (b[:, None] == b) & (i[:, None] < i)
    tot = z.sum(2)
    return {
        "any pair of worlds": (r[up] ** 2).mean(),
        "closest pair of worlds": np.abs(r[up]).max(),
        "neighbouring seeds": r[i[:-1], i[1:]].mean(),
        "world and its placebo": r[i, i + h].mean(),
        "worlds of one dataset": r[:h, :h][same].mean(),
        "cells inside a world": (tot.sum(1) ** 2).sum() / (tot**2).sum(),
    }


def permutation_test(x, n_perm, seed=0):
    """Null: every cell (feature x region) keeps its own time series, but the worlds are dealt out again per cell. This keeps
    autocorrelation and skewed counts, and removes every link between worlds and between the cells of one world."""
    z = standardize(x.astype(float))
    rng = np.random.default_rng(seed)
    obs = statistics(z)
    c = np.arange(z.shape[1])
    null = {k: [] for k in obs}
    for _ in range(n_perm):
        p = np.argsort(rng.random(z.shape[:2]), axis=0)
        for k, v in statistics(z[p, c]).items():
            null[k].append(v)
    out = []
    for k, v in obs.items():
        d = np.array(null[k])
        far = np.abs(d - d.mean()) >= abs(v - d.mean()) - 1e-12
        out.append(
            {
                "check": k,
                "observed": v,
                "expected": d.mean(),
                "null_sd": d.std(),
                "z": (v - d.mean()) / d.std(),
                "p": (1 + far.sum()) / (1 + n_perm),
            }
        )
    return out


def plant(x, share, seed=0):
    """Positive control: in every second world, a share of cell-months is copied from the previous world."""
    y = x.copy()
    m = np.random.default_rng(seed).random(y[1::2].shape) < share
    y[1::2][m] = x[::2][m]
    return y
