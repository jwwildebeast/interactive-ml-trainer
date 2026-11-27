"""EDA page: a full ydata-profiling report on the uploaded dataset."""

import streamlit as st

st.set_page_config(page_title="Explore Data", page_icon="📊", layout="wide")

from ydata_profiling import ProfileReport

st.title("📊 Explore Data")

df = st.session_state.get("df_raw")
if df is None:
    st.warning("Load a dataset on the **Home** page first.")
    st.stop()

st.caption("Full automated exploratory report: distributions, correlations, missing values, and more.")

with st.spinner("Generating profile report — this can take a moment for large files..."):
    profile = ProfileReport(df, title="Dataset Profile", explorative=True)
    st.iframe(profile.to_html(), height=1000, width="stretch")
