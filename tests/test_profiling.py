from src.profiling import build_profile_html, start_profile_generation


def test_build_profile_html_returns_html(synthetic_df):
    html = build_profile_html(synthetic_df)
    assert "<html" in html.lower()


def test_start_profile_generation_runs_in_background_and_completes(synthetic_df):
    future = start_profile_generation(synthetic_df)
    html = future.result(timeout=60)
    assert "<html" in html.lower()
