"""Random Forest page: configure hyperparameters, train live, inspect results."""

import streamlit as st

st.set_page_config(page_title="Random Forest", page_icon="🌲", layout="wide")

from src.rf_model import RFConfig, train_random_forest
from src.plotting import confusion_matrix_heatmap, feature_importance_chart, model_comparison_chart
from src.palette import get_palette
from src.theme import is_dark_mode

pal = get_palette(dark=is_dark_mode())

st.title("🌲 Random Forest")

prepared = st.session_state.get("prepared")
if prepared is None:
    st.warning("Prepare your data on the **Home** page first.")
    st.stop()

with st.sidebar:
    st.header("Hyperparameters")
    n_estimators = st.slider("Number of trees", 10, 500, 200, step=10)
    max_depth_choice = st.selectbox("Max depth", ["None (unlimited)", "2", "5", "10", "20", "50"])
    max_depth = None if max_depth_choice.startswith("None") else int(max_depth_choice)
    min_samples_split = st.slider("Min samples to split a node", 2, 20, 2)
    min_samples_leaf = st.slider("Min samples per leaf", 1, 20, 1)
    max_features = st.selectbox("Max features per split", ["sqrt", "log2", None], index=0)
    criterion = st.selectbox("Split criterion", ["gini", "entropy", "log_loss"], index=0)
    balanced = st.checkbox("Balance class weights", value=False)
    random_state = st.number_input("Random seed", min_value=0, max_value=10_000, value=0)

config = RFConfig(
    n_estimators=n_estimators,
    max_depth=max_depth,
    min_samples_split=min_samples_split,
    min_samples_leaf=min_samples_leaf,
    max_features=max_features,
    criterion=criterion,
    class_weight="balanced" if balanced else None,
    random_state=int(random_state),
)

if st.button("Train Random Forest", type="primary"):
    with st.spinner("Training..."):
        st.session_state.rf_result = train_random_forest(prepared, config)

result = st.session_state.get("rf_result")
if result is None:
    st.info("Configure hyperparameters in the sidebar, then train.")
    st.stop()

st.subheader("Results")
metric_cols = st.columns(4)
for col, (name, value) in zip(metric_cols, result.metrics.items()):
    col.metric(name, f"{value:.3f}")

col_left, col_right = st.columns(2)
with col_left:
    st.plotly_chart(confusion_matrix_heatmap(result.confusion_matrix, pal), width="stretch")
with col_right:
    st.plotly_chart(
        feature_importance_chart(result.feature_importances, prepared.feature_cols, pal),
        width="stretch",
    )

st.subheader("Classification report")
st.dataframe(result.classification_report.style.format("{:.3f}"), width="stretch")

lstm_result = st.session_state.get("lstm_result")
if lstm_result is not None:
    st.subheader("vs. LSTM")
    st.plotly_chart(
        model_comparison_chart({"Random Forest": result.metrics, "LSTM": lstm_result.metrics}, pal),
        width="stretch",
    )
