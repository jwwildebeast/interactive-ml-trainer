"""Side-by-side comparison of the two models trained in this session."""

import streamlit as st

st.set_page_config(page_title="Compare Models", page_icon="⚖️", layout="wide")

from src.plotting import model_comparison_chart
from src.palette import get_palette
from src.theme import is_dark_mode

pal = get_palette(dark=is_dark_mode())

st.title("⚖️ Compare Models")

rf_result = st.session_state.get("rf_result")
lstm_result = st.session_state.get("lstm_result")

if rf_result is None or lstm_result is None:
    st.warning("Train both the **Random Forest** and the **LSTM** to see a comparison here.")
    st.stop()

st.plotly_chart(
    model_comparison_chart({"Random Forest": rf_result.metrics, "LSTM": lstm_result.metrics}, pal),
    width="stretch",
)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Random Forest")
    for name, value in rf_result.metrics.items():
        st.metric(name, f"{value:.3f}")
with col_right:
    st.subheader("LSTM")
    for name, value in lstm_result.metrics.items():
        st.metric(name, f"{value:.3f}")

better = "Random Forest" if rf_result.metrics["F1"] >= lstm_result.metrics["F1"] else "LSTM"
st.info(f"**{better}** has the higher weighted F1 score on this split.")
