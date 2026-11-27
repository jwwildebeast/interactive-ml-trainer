from src.theme import is_dark_mode


def test_is_dark_mode_falls_back_to_false_outside_a_running_app():
    # Outside an actual Streamlit script run there's no st.context.theme,
    # so this must degrade to light mode rather than raising.
    assert is_dark_mode() is False
