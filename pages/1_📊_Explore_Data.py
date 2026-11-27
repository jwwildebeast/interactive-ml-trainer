"""EDA page: a full ydata-profiling report on the uploaded dataset.

Generation actually starts on the Home page the moment data is loaded
(see src/profiling.py), so by the time this page is opened the report
is often already done, or at least partway through.
"""

import streamlit as st

st.set_page_config(page_title="Explore Data", page_icon="📊", layout="wide")

from src.profiling import start_profile_generation

st.title("📊 Explore Data")

df = st.session_state.get("df_raw")
if df is None:
    st.warning("Load a dataset on the **Home** page first.")
    st.stop()

st.caption("Full automated exploratory report: distributions, correlations, missing values, and more.")

future = st.session_state.get("profile_future")
if future is None:
    future = start_profile_generation(df)
    st.session_state.profile_future = future

with st.spinner("Generating profile report — this started in the background when the data was loaded..."):
    html = future.result()

st.iframe(html, height=1000, width="stretch")
