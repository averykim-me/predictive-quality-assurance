"""E4c: test orders when TCs differ in length and in their chance to catch a bug, compared within a time budget.

An order is planned from what is assumed about each TC: the expected bugs of its subtopic, its detection chance and its minutes. It is
scored with the true values. As in core/priority.py, runs catch a bug independently of each other, and expected values are exact.
"""

import numpy as np
import pandas as pd


def plan(rate, subtopic, detect_p, minutes, tie):
    """Order by expected bugs caught per minute. rate: expected bugs in the subtopic of each TC. A TC only helps if the TCs of its
    subtopic that ran before it missed the bug: gain = rate · p · Π(1 − earlier p) / minutes. Inside a subtopic the best order is by
    p / minutes, so the gains shrink along it, and sorting all of them gives the greedy order."""
    rate, p, minutes = (np.broadcast_to(np.asarray(x, float), len(subtopic)) for x in (rate, detect_p, minutes))
    value, missed = np.empty(len(subtopic)), {}
    for i in np.lexsort((tie, -p / minutes)):
        before = missed.get(subtopic[i], 1.0)
        value[i] = rate[i] * before * p[i] / minutes[i]
        missed[subtopic[i]] = before * (1 - p[i])
    return np.lexsort((tie, -value))


def coverage_first(subtopic, rng):
    """Random order with one TC of every subtopic first. Uses no risk model and no durations."""
    order = rng.permutation(len(subtopic))
    first = pd.Series(pd.factorize(pd.Series(subtopic))[0][order]).duplicated().values
    return np.r_[order[~first], order[first]]


def within(order, minutes, budget):
    """The TCs that are run: in order, and one that does not fit into the time that is left is skipped."""
    run, left = [], budget + 1e-9
    for i in order:
        if minutes[i] <= left:
            run.append(i)
            left -= minutes[i]
    return run


def score(order, subtopic, detect_p, minutes, bugs, budgets):
    """Expected share of all bugs caught within each share of the suite's total time, and the cost-aware APFD (`apfd_c`): the average
    share of the total time that is still left when a bug is found. bugs: subtopic of each bug. A bug nobody can catch counts as 0."""
    total, out = minutes.sum(), {}
    for b in budgets:
        run = within(order, minutes, b * total)
        missed = {}
        for i in run:
            missed[subtopic[i]] = missed.get(subtopic[i], 1.0) * (1 - detect_p[i])
        out[f"caught_{b:g}"] = float(np.mean([1 - missed.get(s, 1.0) for s in bugs]))
    left, missed, found = total, {}, {}
    for i in order:
        s, before = subtopic[i], missed.get(subtopic[i], 1.0)
        found[s] = found.get(s, 0.0) + before * detect_p[i] * (left - minutes[i] / 2) / total
        missed[s] = before * (1 - detect_p[i])
        left -= minutes[i]
    return {**out, "apfd_c": float(np.mean([found.get(s, 0.0) for s in bugs]))}


# ---------------------------------------------------------------- what a team can learn from its own history, up to the end of month t
def past_bugs(bugs, t):
    """Bugs filed up to the end of month t per (feature, subtopic), over all regions."""
    b = bugs[bugs.created.str[:7] <= t]
    return b.groupby(["true_feature", "subtopic"]).size()


def history_shares(counts, tcs):
    """{(feature, subtopic): share of the feature's bugs}, over the subtopics that have a TC. One extra bug per subtopic keeps a
    subtopic without past bugs possible."""
    keys = pd.MultiIndex.from_frame(tcs[["feature", "subtopic"]].drop_duplicates())
    n = counts.reindex(keys, fill_value=0) + 1.0
    return (n / n.groupby(level=0).transform("sum")).to_dict()


def history_detection(tcs, test_exec, bugs, region, t, strength=4):
    """Estimated detection chance per TC: its fail rate in months with a filed bug in its subtopic, pulled towards the average of all
    TCs of the region by `strength` runs. tcs is indexed by tc_no."""
    b = bugs[(bugs.true_region == region) & (bugs.created.str[:7] <= t)]
    live = set(zip(b.true_feature, b.subtopic, b.created.str[:7]))
    e = test_exec[(test_exec.region == region) & (test_exec.period <= t)]
    own = tcs.reindex(e.tc_no)
    e = e[[k in live for k in zip(own.feature, own.subtopic, e.period)]]
    if e.empty:
        return None
    n = e.groupby("tc_no")[["executions", "failures"]].sum().reindex(tcs.index, fill_value=0)
    mean = n.failures.sum() / n.executions.sum()
    return ((n.failures + strength * mean) / (n.executions + strength)).clip(0.01, 0.99).values
