"""Detects whether the viewer currently has Streamlit's Light or Dark mode
active, so charts can be built to match. Streamlit's own Light/Dark/"Use
system setting" toggle lives in the hamburger menu; this just reads it.
"""

import streamlit as st


def is_dark_mode() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False
