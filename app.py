"""Home page: upload a CSV, pick columns, configure the train/test split."""

import streamlit as st

st.set_page_config(page_title="Interactive ML Trainer", page_icon="📈", layout="wide")

import pandas as pd

from src.preprocessing import (
    detect_datetime_columns,
    detect_numeric_columns,
    guess_target_column,
    prepare_dataset,
)
from src.sample_data import load_sample_data, SAMPLE_DESCRIPTION
from src.plotting import class_balance_chart
from src.profiling import start_profile_generation
from src.palette import get_palette
from src.theme import is_dark_mode

pal = get_palette(dark=is_dark_mode())

st.title("📈 Interactive ML Trainer")
st.markdown(
    "Upload any labeled, tabular dataset and train a **Random Forest** and an "
    "**LSTM** on it from scratch, right in the browser — no pre-trained models. "
    "Tune each model's hyperparameters, inspect the results, and compare the two."
)

if "df_raw" not in st.session_state:
    st.session_state.df_raw = None
if "prepared" not in st.session_state:
    st.session_state.prepared = None
if "rf_result" not in st.session_state:
    st.session_state.rf_result = None
if "lstm_result" not in st.session_state:
    st.session_state.lstm_result = None

st.subheader("1. Get data in")

col_upload, col_sample = st.columns([2, 1])
with col_upload:
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
with col_sample:
    st.write("")
    st.write("")
    use_sample = st.button("Use the bundled sample dataset instead", width="stretch")

if use_sample:
    st.session_state.df_raw = load_sample_data()
    st.session_state.prepared = None
    st.session_state.uploaded_file_signature = None
    st.session_state.profile_future = start_profile_generation(st.session_state.df_raw)
    st.info(SAMPLE_DESCRIPTION)
elif uploaded_file is not None:
    file_signature = (uploaded_file.name, uploaded_file.size)
    if st.session_state.get("uploaded_file_signature") != file_signature:
        try:
            new_df = pd.read_csv(uploaded_file)
            st.session_state.df_raw = new_df
            st.session_state.prepared = None
            st.session_state.uploaded_file_signature = file_signature
            st.session_state.profile_future = start_profile_generation(new_df)
        except Exception as e:
            st.error(f"Couldn't read that file as a CSV: {e}")

df = st.session_state.df_raw

if df is None:
    st.info("Upload a CSV or use the sample dataset to get started.")
    st.stop()

st.success(f"Loaded **{len(df):,}** rows and **{len(df.columns)}** columns.")
with st.expander("Preview the first few rows"):
    st.dataframe(df.head(20), width="stretch")

st.subheader("2. Choose your columns")

datetime_cols = detect_datetime_columns(df)
default_target = guess_target_column(df)
all_cols = list(df.columns)

target_col = st.selectbox(
    "Target column (what you want to predict)",
    options=all_cols,
    index=all_cols.index(default_target) if default_target in all_cols else 0,
)

datetime_col = st.selectbox(
    "Timestamp column (optional — used to keep rows in chronological order for the LSTM)",
    options=["(none)"] + datetime_cols,
    index=1 if datetime_cols else 0,
)
datetime_col = None if datetime_col == "(none)" else datetime_col

exclude = {target_col} | ({datetime_col} if datetime_col else set())
numeric_defaults = detect_numeric_columns(df, exclude=list(exclude))

feature_cols = st.multiselect(
    "Feature columns (numeric inputs to the models)",
    options=[c for c in all_cols if c not in exclude],
    default=numeric_defaults,
)

num_classes = df[target_col].nunique() if target_col else 0
st.caption(f"Target **{target_col}** has **{num_classes}** unique classes.")
if num_classes >= 2:
    st.plotly_chart(
        class_balance_chart(df[target_col], sorted(df[target_col].dropna().unique(), key=str), pal),
        width="stretch",
    )

st.subheader("3. Train/test split")
col_a, col_b = st.columns(2)
with col_a:
    test_size = st.slider("Test set size", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
with col_b:
    random_state = st.number_input("Random seed", min_value=0, max_value=10_000, value=0, step=1)

if st.button("Prepare data", type="primary", disabled=not feature_cols):
    try:
        prepared = prepare_dataset(
            df, target_col=target_col, feature_cols=feature_cols,
            datetime_col=datetime_col, test_size=test_size, random_state=int(random_state),
        )
        st.session_state.prepared = prepared
        st.session_state.rf_result = None
        st.session_state.lstm_result = None
        st.session_state.column_choices = {
            "target_col": target_col,
            "feature_cols": feature_cols,
            "datetime_col": datetime_col,
            "test_size": test_size,
            "random_state": int(random_state),
        }
        st.success(
            f"Ready: {len(prepared.x_train)} training rows, {len(prepared.x_test)} test rows, "
            f"{prepared.num_classes} classes, {prepared.num_features} features."
        )
    except ValueError as e:
        st.error(str(e))

if not feature_cols:
    st.warning("Select at least one feature column to continue.")

if st.session_state.prepared is not None:
    st.success("Data is prepared. Head to **Explore Data**, **Random Forest**, or **LSTM** in the sidebar.")
