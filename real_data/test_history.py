"""RQ5 on public test histories: does knowing where tests failed before improve a test order, if the budget is time?

Plan and reading: docs/test_history_study.md, written before any order was scored. Data: real_data/fetch_tests.py (RTPTorrent).

  python real_data/test_history.py describe    spread of durations and of failures, used to set E4c → test_history_spread.csv
  python real_data/test_history.py             scores the orders → test_history_projects.csv, test_history.json

The unit is a test class. "New failure": the class fails and did not fail when it ran last (or never ran before). Tests that keep failing
until somebody repairs them are easy to predict and need no model.
"First failure" (added after the result, exploratory): the class never failed before, so its own history says nothing.
"""

import json, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from core.evaluation import mean_ci
from core.time_budget import within

RAW = os.path.join(HERE, "raw", "rtptorrent")
# Fixed before the first run
BUDGETS = (0.1, 0.25, 0.5)  # share of the job's total test time; 0.25 decides
MIN_TESTS, MIN_HISTORY, MIN_BUILDS = 10, 20, 10  # test classes per job, earlier jobs, scored builds per project
GAP = 100  # job ids of one build follow each other; jobs this close before a build are not used as its history
PRIOR = (
    1  # expected failures the prior is worth: a class is pulled towards its package, and a package towards the project
)
N_RANDOM = 20
ORDERS = ["random", "one per package first", "shortest first", "recently failed first", "risk, no time",
          "risk per second, no packages", "risk per second", "oracle"]  # fmt: skip
PAIRS = {
    "risk (main)": ("risk per second", "shortest first"),
    "time": ("risk per second", "risk, no time"),
    "packages": ("risk per second", "risk per second, no packages"),
    "shortest first against random": ("shortest first", "random"),
    "packages first against random": ("one per package first", "random"),
    "recently failed against random": ("recently failed first", "random"),
    "risk against recently failed (exploratory)": ("risk per second", "recently failed first"),
    "room left": ("oracle", "risk per second"),
}


class History:
    """What is known about every test class after the jobs added so far."""

    def __init__(self, package):
        n = len(package)
        self.package, self.runs, self.new, self.failing = package, np.zeros(n), np.zeros(n), np.zeros(n, bool)
        self.seconds, self.recent, self.jobs = np.full(n, np.nan), np.zeros(n), 0

    def add(self, test, seconds, failed):
        """One job. Durations and recent failures are running averages (weight of the newest run: 0.3 and 0.8)."""
        self.new[test] += self.is_new(test, failed)
        self.runs[test] += 1
        old = self.seconds[test]
        self.seconds[test] = np.where(np.isnan(old), seconds, 0.7 * old + 0.3 * seconds)
        self.recent[test] = 0.2 * self.recent[test] + 0.8 * failed
        self.failing[test] = failed
        self.jobs += 1

    def is_new(self, test, failed):
        return failed & ~self.failing[test]

    def risk(self, packages=True):
        """Expected new failures per run. A class with a short history gets the rate of its package or of the project."""
        base = (self.new.sum() + 1) / (self.runs.sum() + 1000)
        if packages:
            count = lambda x: np.bincount(self.package, x, minlength=self.package.max() + 1)[self.package]
            base = (count(self.new) + PRIOR) / (count(self.runs) + PRIOR / base)
        return (self.new + PRIOR) / (self.runs + PRIOR / base)


def orders(h, test, seconds, failed, rng):
    """{order: planned positions}. Only the oracle sees this job's results and durations. An unknown duration is the median of the job."""
    known = h.seconds[test]
    planned = np.maximum(
        np.where(np.isnan(known), np.nanmedian(known) if (~np.isnan(known)).any() else 1.0, known), 0.001
    )
    tie = rng.random(len(test))
    first = lambda value: np.lexsort((tie, -value))
    shuffled = [rng.permutation(len(test)) for _ in range(N_RANDOM)]
    spread = []
    for o in shuffled:
        repeat = pd.Series(h.package[test][o]).duplicated().values
        spread.append(np.r_[o[~repeat], o[repeat]])
    return {
        "random": shuffled,
        "one per package first": spread,
        "shortest first": [first(1 / planned)],
        "recently failed first": [first(h.recent[test])],
        "risk, no time": [first(h.risk()[test])],
        "risk per second, no packages": [first(h.risk(packages=False)[test] / planned)],
        "risk per second": [first(h.risk()[test] / planned)],
        "oracle": [np.lexsort((seconds, ~failed))],
    }


def score_job(h, test, seconds, failed, rng):
    """One row per order: share of the target failures caught within each budget, for new failures and for all failures."""
    new, seconds = h.is_new(test, failed), np.maximum(seconds, 0.001)
    rows = []
    for name, plans in orders(h, test, seconds, new, rng).items():
        row = {"order": name}
        for b in BUDGETS:
            runs = [within(o, seconds, b * seconds.sum()) for o in plans]
            for what, target in (("new", new), ("all", failed), ("first", new & (h.new[test] == 0))):
                row[f"{what}_{b:g}"] = (
                    np.mean([target[r].sum() for r in runs]) / target.sum() if target.any() else np.nan
                )
            row[f"noticed_{b:g}"] = np.mean([new[r].any() for r in runs])
        row["share_first"] = (new & (h.new[test] == 0)).sum() / new.sum()
        rows.append(row)
    return rows


def score_project(name, t, failed_jobs):
    """t: job, test, seconds, failed. failed_jobs: build, job. Mean per order over builds, each the mean over its jobs."""
    tests = t.test.astype("category")
    names = pd.Series(tests.cat.categories.astype(str))
    history = History(pd.factorize(names.str.rpartition(".")[0])[0])
    t = pd.DataFrame({"job": t.job.values, "test": tests.cat.codes.values, "seconds": t.seconds.clip(lower=0).fillna(0).values, "failed": t.failed.values.astype(bool)})  # fmt: skip
    t = t.sort_values("job", kind="stable")
    jobs, start = np.unique(t.job.values, return_index=True)
    end = np.r_[start[1:], len(t)]
    test, seconds, failed = t.test.values, t.seconds.values.astype(float), t.failed.values
    part = lambda j: (test[start[j] : end[j]], seconds[start[j] : end[j]], failed[start[j] : end[j]])
    where, added, rows, rng = {job: j for j, job in enumerate(jobs)}, 0, [], np.random.default_rng(0)
    builds = failed_jobs.groupby("build").job.agg(["min", list]).sort_values("min")
    for build, (first, own) in builds.iterrows():
        while added < len(jobs) and jobs[added] < first - GAP:
            history.add(*part(added))
            added += 1
        for job in own:
            if job not in where or history.jobs < MIN_HISTORY:
                continue
            x = part(where[job])
            if len(x[0]) >= MIN_TESTS and x[1].sum() > 0 and history.is_new(x[0], x[2]).any():
                rows += [{"build": build, **r} for r in score_job(history, *x, rng)]
    if not rows:
        return pd.DataFrame()
    per_build = pd.DataFrame(rows).groupby(["order", "build"]).mean()
    out = per_build.groupby("order").mean().reindex(ORDERS)
    return out.assign(project=name, builds=per_build.index.get_level_values("build").nunique()).reset_index()


def spread(name, t):
    """How unequal are test durations, and new failures between packages? Standard deviations on the log scale, as in E4c."""
    tests = t.test.astype("category")
    package = pd.Series(tests.cat.categories.astype(str)).str.rpartition(".")[0]
    t = pd.DataFrame({"job": t.job.values, "test": tests.cat.codes.values, "seconds": t.seconds.values, "failed": t.failed.values.astype(bool)})  # fmt: skip
    t = t.sort_values(["test", "job"], kind="stable")
    before = t.groupby("test").failed.shift(1, fill_value=False).astype(bool)
    t["new"] = t.failed & ~before
    g = t.groupby("test").agg(seconds=("seconds", "mean"), runs=("job", "size"), new=("new", "sum"))
    p = g.groupby(package.reindex(g.index).values)[["runs", "new"]].sum()
    expected = p.runs * p.new.sum() / p.runs.sum()
    extra = (((p.new - expected) ** 2).sum() - expected.sum()) / (expected**2).sum()  # variance beyond a Poisson count
    top = p.new.sort_values(ascending=False)
    return {
        "project": name,
        "jobs": t.job.nunique(),
        "test_classes": len(g),
        "packages": len(p),
        "new_failures": int(p.new.sum()),
        "log_seconds_sd": np.log(g.seconds[g.seconds > 0]).std(),
        "package_log_sd": np.sqrt(np.log1p(max(extra, 0))),
        "share_of_top_fifth_of_packages": top.head(int(np.ceil(len(p) / 5))).sum() / max(top.sum(), 1),
    }


def load(name):
    read = lambda s: pd.read_parquet(os.path.join(RAW, f"{name}{s}.parquet"))
    return read(""), read("-failed")


def run(job):
    name, describe = job
    t, failed_jobs = load(name)
    return spread(name, t) if describe else score_project(name, t, failed_jobs)


def summarize(d):
    """Every project counts once. Intervals are 95% t-intervals over the projects."""
    d = d[d.builds >= MIN_BUILDS]
    metrics = [c for c in d if c.partition("_")[0] in ("new", "all", "first", "noticed")]
    ci = lambda x: dict(zip(("mean", "ci95_half", "projects"), (round(float(v), 4) for v in mean_ci(x))))
    w = d.pivot(index="project", columns="order")
    level = {o: {m: ci(w[(m, o)]) for m in metrics} for o in ORDERS}
    differences = {}
    for what, (a, b) in PAIRS.items():
        x = {m: w[(m, a)] - w[(m, b)] for m in metrics}
        differences[what] = {
            "order": a,
            "against": b,
            **{m: {**ci(v), "wins": int((v > 0).sum())} for m, v in x.items()},
        }
    return {
        "projects": len(w),
        "builds": int(d.groupby("project").builds.first().sum()),
        "orders": level,
        "differences": differences,
    }


def main():
    describe = "describe" in sys.argv[1:]
    names = sorted(f[: -len("-failed.parquet")] for f in os.listdir(RAW) if f.endswith("-failed.parquet"))
    names.sort(key=lambda n: -os.path.getsize(os.path.join(RAW, f"{n}.parquet")))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 6))) as ex:
        found = list(ex.map(run, [(n, describe) for n in names]))
    if describe:
        d = pd.DataFrame(found).sort_values("project")
        d.round(4).to_csv(os.path.join(HERE, "test_history_spread.csv"), index=False)
        print(d.round(2).to_string(index=False), "\n", d.median(numeric_only=True).round(2).to_string())
        return
    d = pd.concat(found).sort_values(["project"], kind="stable")
    d.round(4).to_csv(os.path.join(HERE, "test_history_projects.csv"), index=False)
    result = summarize(d)
    with open(os.path.join(HERE, "test_history.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result["differences"], indent=1))


if __name__ == "__main__":
    main()
