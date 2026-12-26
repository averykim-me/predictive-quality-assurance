"""The fictional service that every module and script describes: regions, calendar and release months. Defined only here.

The business impact of each feature is a setting, so it is in configs/experiment_config.yaml (`business_impact`).
"""

import pandas as pd

REGIONS = {
    "R1": "2023-01",
    "R2": "2023-07",
    "R3": "2024-06",
    "R4": "2026-05",
}  # launch month; R4 = new market (cold start)
PERIODS = [str(p) for p in pd.period_range("2023-01", "2026-12", freq="M")]
END = pd.Period(PERIODS[-1], "M").end_time.normalize()  # last day of the data
RELEASE_MONTHS = ("03", "06", "09", "11")  # quarterly big releases
