"""Validated, colorblind-safe colors shared by every chart in the app.

Each role has a light- and a dark-mode value, selected per the active
Streamlit theme (see src/theme.py) rather than auto-inverted.
"""

CATEGORICAL_LIGHT = [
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

CATEGORICAL_DARK = [
    "#338ced",  # blue
    "#e76624",  # orange
    "#00a888",  # aqua
    "#d28e05",  # yellow
    "#e24d8b",  # magenta
    "#0aac23",  # green
    "#9887ef",  # violet
    "#eb6263",  # red
    "#a8794f",  # brown (extension, lightened for dark surface)
    "#9c9c9c",  # gray (extension, matches dark secondary ink)
]

# Single-hue sequential ramp (dim -> bright), used for magnitude encodings
# such as confusion-matrix cell counts, never for categorical identity.
SEQUENTIAL_BLUE_LIGHT = [
    "#cce3fd", "#9dc8f7", "#84b9f3", "#6aabf1",
    "#519ced", "#338ced", "#257de0", "#2370cd",
    "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]

SEQUENTIAL_BLUE_DARK = [
    "#1a2c40", "#1c3552", "#1e3e64", "#204776",
    "#215088", "#23599a", "#2563ac", "#2f72c0",
    "#3f84d6", "#5a9ce6", "#7fb6ee", "#a8cff5",
]

TEXT_PRIMARY_LIGHT = "#191919"
TEXT_SECONDARY_LIGHT = "#666666"
GRIDLINE_LIGHT = "#e7e7e7"
BASELINE_LIGHT = "#c2c2c2"
SURFACE_LIGHT = "#ffffff"

TEXT_PRIMARY_DARK = "#efefef"
TEXT_SECONDARY_DARK = "#9c9c9c"
GRIDLINE_DARK = "#303030"
BASELINE_DARK = "#474747"
SURFACE_DARK = "#191919"


class Palette:
    """A resolved set of colors for one mode (light or dark)."""

    def __init__(self, dark: bool):
        self.categorical = CATEGORICAL_DARK if dark else CATEGORICAL_LIGHT
        self.sequential_blue = SEQUENTIAL_BLUE_DARK if dark else SEQUENTIAL_BLUE_LIGHT
        self.text_primary = TEXT_PRIMARY_DARK if dark else TEXT_PRIMARY_LIGHT
        self.text_secondary = TEXT_SECONDARY_DARK if dark else TEXT_SECONDARY_LIGHT
        self.gridline = GRIDLINE_DARK if dark else GRIDLINE_LIGHT
        self.baseline = BASELINE_DARK if dark else BASELINE_LIGHT
        self.surface = SURFACE_DARK if dark else SURFACE_LIGHT
        self.series_a = self.categorical[0]  # "primary" series (train, Random Forest)
        self.series_b = self.categorical[1]  # "secondary" series (validation, LSTM)

    def class_color_map(self, class_labels):
        return {label: self.categorical[i % len(self.categorical)] for i, label in enumerate(class_labels)}


def get_palette(dark: bool = False) -> Palette:
    return Palette(dark)
