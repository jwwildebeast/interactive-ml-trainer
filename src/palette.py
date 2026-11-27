"""Validated, colorblind-safe colors shared by every chart in the app."""

CATEGORICAL = [
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
    "#8c6239",  # brown (extension beyond the 8 CVD-validated slots)
    "#707070",  # gray (extension beyond the 8 CVD-validated slots)
]

# Single-hue sequential ramp (light -> dark), used for magnitude encodings
# such as confusion-matrix cell counts, never for categorical identity.
SEQUENTIAL_BLUE = [
    "#cce3fd", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd",
    "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]

SERIES_A = CATEGORICAL[0]  # blue: "primary" series (e.g. train, Random Forest)
SERIES_B = CATEGORICAL[1]  # orange: "secondary" series (e.g. validation, LSTM)

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
BASELINE = "#c2c2c2"


def class_color_map(class_labels):
    """Map each class label to a stable color, reused across every page."""
    return {label: CATEGORICAL[i % len(CATEGORICAL)] for i, label in enumerate(class_labels)}
