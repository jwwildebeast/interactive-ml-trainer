"""Runs the ydata-profiling report in a background thread so it can start
the moment data is loaded, instead of only when the Explore Data page is
opened. A small fixed-size pool bounds how much CPU this can use at once
across concurrent users on the same deployment.
"""

from concurrent.futures import ThreadPoolExecutor, Future

import pandas as pd
from ydata_profiling import ProfileReport

_executor = ThreadPoolExecutor(max_workers=2)


def build_profile_html(df: pd.DataFrame) -> str:
    profile = ProfileReport(df, title="Dataset Profile", explorative=True)
    return profile.to_html()


def start_profile_generation(df: pd.DataFrame) -> Future:
    """Kick off report generation now; call .result() later to wait for it."""
    return _executor.submit(build_profile_html, df)
