# Interactive ML Trainer

An interactive Streamlit app that trains a **Random Forest** and an **LSTM**
live, in the browser, on whatever labeled tabular dataset you upload — no
pre-trained models. It ships with a vibration-sensor fault-diagnosis sample
dataset (rotating-machinery sensor readings labeled with 10 induced fault
conditions) to try it out, but works on any CSV with a target column and
numeric features.

**[Live demo →](https://p75x4ucd6irncs69hakfmr.streamlit.app/)**
**[GitHub repo →](https://github.com/jwwildebeast/interactive-ml-trainer)**

![Python](https://img.shields.io/badge/python-3.11-blue)
![Streamlit](https://img.shields.io/badge/streamlit-1.60-FF4B4B)
![Tests](https://img.shields.io/badge/tests-38%20passing-brightgreen)

## Screenshots

| | |
|---|---|
| ![Home](docs/screenshots/01_home.png) | ![Explore Data](docs/screenshots/02_explore.png) |
| Home — column selection, train/test split | Explore Data — automated EDA report |
| ![Random Forest](docs/screenshots/03_random_forest.png) | ![LSTM](docs/screenshots/04_lstm.png) |
| Random Forest — live training & results | LSTM — architecture, training curves & results |
| ![Compare Models](docs/screenshots/05_compare.png) | |
| Compare Models | |

## What it does

1. **Home** — upload a CSV (or use the bundled sample dataset), pick the
   target and feature columns, and configure the train/test split.
2. **Explore Data** — a full [ydata-profiling](https://github.com/ydataai/ydata-profiling)
   report: distributions, correlations, missing values.
3. **Random Forest** — tune hyperparameters (tree count, depth, split
   criterion, class weighting, ...) in the sidebar and train on the spot.
   Shows accuracy/precision/recall/F1, a confusion matrix, and feature
   importances.
4. **LSTM** — tune the sequence length and architecture (layers, units,
   dropout, dense head, optimizer, learning rate, epochs, batch size) and
   train with a live progress bar. Sequences are built from chronologically
   sorted rows and never cross a label boundary, so the model only ever sees
   a real, continuous run of one condition. Shows the same metrics plus
   training curves and per-class ROC curves.
5. **Compare Models** — a side-by-side comparison of whatever you've trained
   this session.

## Why it trains live instead of shipping pre-trained models

An earlier version of this project loaded two fixed pre-trained models and
only ran inference on them — so "upload your data" didn't actually do
anything with your data beyond running it through a model trained on a
different, specific dataset. This version generalizes the preprocessing
(arbitrary target/feature columns, any number of classes) and genuinely
fits both models to whatever you upload.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
# or: ./run_app.sh
```

## Running the tests

```bash
pip install pytest pytest-cov
pytest --cov=src --cov-report=term-missing
```

Core logic (preprocessing, sequence windowing, metrics, model training,
chart building) is covered by unit tests in `tests/`. The Streamlit pages
themselves are additionally exercised end-to-end with
[`streamlit.testing.v1.AppTest`](https://docs.streamlit.io/library/api-reference/app-testing)
to catch runtime errors that pure unit tests can't see.

## Project structure

```text
app.py                      # Home page: upload, column selection, train/test split
pages/
  1_📊_Explore_Data.py      # ydata-profiling EDA report
  2_🌲_Random_Forest.py     # RF hyperparameters + training + results
  3_🧠_LSTM.py              # LSTM architecture + training + results
  4_⚖️_Compare_Models.py    # Side-by-side comparison
src/
  preprocessing.py          # Column detection, cleaning, label encoding, flat train/test split
  sequences.py               # Sliding-window sequence construction for the LSTM
  rf_model.py                # Random Forest training wrapper
  lstm_model.py               # LSTM architecture + training wrapper
  metrics.py                  # Shared evaluation metrics
  plotting.py                  # Plotly chart builders (validated, colorblind-safe palette)
  palette.py                    # Light/dark color palettes
  theme.py                       # Detects the active Streamlit Light/Dark mode
  profiling.py                    # Runs the EDA report in a background thread
  sample_data.py                   # Bundled sample dataset loader
data/sample_vibration_data.csv     # Sample dataset
docs/screenshots/                   # Screenshots used in this README
tests/                                # Unit tests for everything in src/
legacy/                                # Prior version's code and pre-trained model artifacts (not deployed)
```

## Dataset

The bundled sample (`data/sample_vibration_data.csv`) contains two-channel
accelerometer readings (bias, direct/velocity RMS, direct/velocity peak)
from a rotating-machinery test rig, labeled with 10 induced conditions:
`baseline`, `angular_misalignment`, `offset_misalignment`, `bent_shaft`,
`eccentric_rotor`, `imbalance`, `looseness`, `faulted_bearings`,
`faulted_coupling`, `resonance_beam`.

## Deployment

Deployed on [Streamlit Community Cloud](https://streamlit.io/cloud) from
this repository's `main` branch, entry point `app.py`.
