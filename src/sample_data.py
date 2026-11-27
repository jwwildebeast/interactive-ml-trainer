"""Loads the bundled sample dataset so users can try the app without a file."""

from pathlib import Path

import pandas as pd

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_vibration_data.csv"
SAMPLE_DESCRIPTION = (
    "Vibration-sensor readings from a rotating-machinery test rig: two "
    "accelerometer channels (bias, RMS, peak and velocity features) "
    "labeled with 10 induced fault conditions, e.g. imbalance, bent shaft, "
    "faulted bearings, misalignment."
)


def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_PATH)
