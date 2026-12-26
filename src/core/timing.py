"""E10: three dates of an inquiry, and the VOC inputs each one allows at the end of month t.

  occurred_at    the customer meets the problem
  received_at    support receives the inquiry = occurred_at + a reporting lag. Nothing about it is known earlier.
  registered_at  the tracker issue of its bug is filed (empty: no bug behind it). The link is visible from max(received, registered).

E1-E9 have a single inquiry date, so there occurred_at = received_at.
"""

import numpy as np
import pandas as pd
from .domain import END
from .features import VOC_FEATS, voc_cubes, _shift
from .simulate import stream

EXTRA = {"recency": ["voc_last14"], "pending": ["voc_pending_now", "voc_pending_prev1"]}
NEVER = "9999-12"
# variant: (base columns by which date, extra inputs)
VARIANTS = {
    "received": ("received", []),  # the definition used so far
    "occurred_leaky": ("occurred_leaky", []),  # WRONG on purpose: counts inquiries before they are received
    "occurred": ("occurred", []),  # by occurrence, but only what has been received by the end of t
    "registered": ("registered", []),  # VOC only once it is linked to a filed issue
    "received + recency": ("received", EXTRA["recency"]),
    "received + pending": ("received", EXTRA["pending"]),  # received, but no issue filed yet
    "received + pending, 50% linked": ("received", ["half_" + c for c in EXTRA["pending"]]),
    "all": ("occurred", EXTRA["recency"] + EXTRA["pending"]),
}


def arm_inquiries(own, other):
    """(voc, registered_at) for both arms. The placebo swaps the missed-bug inquiries for those of `other`, as simulate() does."""
    v, r, e = own["voc"], own["voc_registered_at"], other["escape_inquiries"]
    keep = r.isna().values
    swapped = pd.concat([v[keep], e[[c for c in v if c in e]]], ignore_index=True)
    return {"linked": (v, r.values), "placebo": (swapped, np.r_[r[keep].values, e.registered_at.values])}


def add_dates(voc, registered, seed, lag):
    """voc.created_at becomes the occurrence date. Inquiries received after the end of the data are dropped."""
    r = stream(seed, "report_lag")
    v = voc.assign(occurred_at=voc.created_at, registered_at=np.asarray(registered, dtype=object))
    v["link_draw"] = stream(seed, "link_recorded").random(len(v))
    day = pd.to_datetime(v.occurred_at) + pd.to_timedelta(
        np.floor(r.exponential(lag, len(v))) if lag else np.zeros(len(v)), unit="D"
    )
    v["received_at"] = day.dt.strftime("%Y-%m-%d")
    return v[(day <= END).values].reset_index(drop=True)


def timing_cubes(g, v):
    """v: the three dates, link_draw, feature, scope and the other columns voc_cubes needs. Returns {(base, column): cube}."""
    rec, occ = v.received_at.str[:7], v.occurred_at.str[:7]
    d = (v.scope == "defect").values
    by = lambda rows, date: voc_cubes(g, rows.assign(created_at=date))
    base = {"received": by(v, v.received_at), "occurred_leaky": by(v, v.occurred_at)}
    # by occurrence as of the end of t: this month = occurred and received in t; last month = occurred in t-1, received by the end of t
    same = v[(occ == rec).values]
    o = by(same, same.received_at)
    late = g.count(
        v.feature[d],
        v.region[d],
        np.where([pd.Period(a, "M") + 1 == pd.Period(b, "M") for a, b in zip(occ[d], rec[d])], rec[d], ""),
    )
    o["voc_defect_prev1"] = _shift(o["voc_defect_count"], 1) + late
    o["voc_defect_cum"] = base["received"]["voc_defect_cum"]
    o["voc_growth_rate"] = (o["voc_defect_count"] - o["voc_defect_prev1"]) / np.maximum(o["voc_defect_prev1"], 1)
    base["occurred"] = o
    has = v.registered_at.notna().values
    rec_day, reg_day = (np.asarray(x.fillna(""), dtype="U10") for x in (v.received_at, v.registered_at))
    seen = np.where(
        has, np.where(reg_day > rec_day, reg_day, rec_day), ""
    )  # the later date; np.maximum on text fails when pyarrow is installed
    k = has & (seen <= END.strftime("%Y-%m-%d"))
    base["registered"] = by(v[k], pd.Series(seen[k], index=v.index[k]))
    out = {(b, c): a for b, cs in base.items() for c, a in cs.items()}
    left = (pd.to_datetime(v.received_at) + pd.offsets.MonthEnd(0) - pd.to_datetime(v.received_at)).dt.days.values
    m = d & (left < 14)
    out[("extra", "voc_last14")] = g.count(v.feature[m], v.region[m], rec[m])
    nxt = (pd.PeriodIndex(rec, freq="M") + 1).astype(str)
    for pre, rate in (("", 1.0), ("half_", 0.5)):  # share of links that support really records
        link = np.where(has & (v.link_draw.values < rate), np.where(has, seen, NEVER), NEVER).astype("U7")
        for name, month in (
            ("voc_pending_now", rec.values.astype("U7")),
            ("voc_pending_prev1", np.asarray(nxt).astype("U7")),
        ):
            m = d & (link > month)
            out[("extra", pre + name)] = g.count(v.feature[m], v.region[m], month[m])
    return out


def variant_columns(cubes, name, at):
    """Inputs of one variant for the panel rows `at` (index arrays of the grid)."""
    base, extra = VARIANTS[name]
    return pd.DataFrame({**{c: cubes[(base, c)][at] for c in VOC_FEATS}, **{c: cubes[("extra", c)][at] for c in extra}})
