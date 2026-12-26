"""E6b, seen from the inquiry: how far ahead of its ticket does an inquiry about a missed bug arrive?

E6b sets the delay from the bug to its ticket. VOC can only add information while an inquiry is in and its ticket is not filed yet.
This counts, on the 160 worlds of E6b, the days from inquiry to ticket and the share of inquiries still without a ticket at the end
of their month, which is when the prediction is made. No model is fit.

Writes out/ticket_gap.csv (about 1.5 minutes with WORKERS=8). WORKERS and WORLDS as in run_power.py.
"""

import _setup  # noqa: F401  (first: threads and path)
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from core.experiment import CFG, workers
from core.paths import out_dir
from core.simulate import simulate
from core.worlds import n_worlds

P = CFG["power"]
SENS = P["sensitivity"]
DELAYS = [7, 14, 35, 56]  # mean days from bug to ticket, as in E6b


def gaps(job):
    delay, seed = job
    q = simulate(seed, **{**SENS["base"], "file_delay": delay, "escape_link": "linked"})["escape_inquiries"]
    inquiry, ticket = pd.to_datetime(q.created_at), pd.to_datetime(q.registered_at)
    return pd.DataFrame(
        {
            "file_delay": delay,
            "days": (ticket - inquiry).dt.days,
            "open": ticket.dt.to_period("M") > inquiry.dt.to_period("M"),
        }
    )


if __name__ == "__main__":
    n = n_worlds(SENS["worlds"], [1])
    jobs = [(d, P["first_seed"] + i) for d in DELAYS for i in range(n)]
    with ProcessPoolExecutor(workers()) as ex:
        g = pd.concat(ex.map(gaps, jobs, chunksize=8)).groupby("file_delay")
    out = pd.DataFrame(
        {
            "inquiries": g.size(),
            "mean_days_inquiry_to_ticket": g.days.mean().round(1),
            "median_days_inquiry_to_ticket": g.days.median(),
            "inquiry_before_ticket": g.days.apply(lambda d: (d > 0).mean()).round(3),
            "no_ticket_at_month_end": g.open.mean().round(3),
        }
    ).reset_index()
    os.makedirs(out_dir(), exist_ok=True)
    out.to_csv(os.path.join(out_dir(), "ticket_gap.csv"), index=False)
    print(out.to_string(index=False))
