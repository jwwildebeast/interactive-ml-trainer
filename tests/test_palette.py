from src.palette import get_palette, CATEGORICAL_LIGHT, CATEGORICAL_DARK


def test_class_color_map_is_stable_and_cycles():
    pal = get_palette(dark=False)
    labels = ["a", "b", "c"]
    mapping = pal.class_color_map(labels)
    assert mapping["a"] == CATEGORICAL_LIGHT[0]
    assert mapping["b"] == CATEGORICAL_LIGHT[1]
    assert mapping["c"] == CATEGORICAL_LIGHT[2]
    assert len(set(mapping.values())) == 3


def test_class_color_map_cycles_past_palette_length():
    pal = get_palette(dark=False)
    labels = [f"class_{i}" for i in range(len(CATEGORICAL_LIGHT) + 2)]
    mapping = pal.class_color_map(labels)
    assert mapping[labels[0]] == mapping[labels[len(CATEGORICAL_LIGHT)]]


def test_dark_palette_uses_dark_colors():
    pal = get_palette(dark=True)
    assert pal.categorical == CATEGORICAL_DARK
    assert pal.surface == "#191919"


def test_light_and_dark_palettes_differ():
    light = get_palette(dark=False)
    dark = get_palette(dark=True)
    assert light.categorical != dark.categorical
    assert light.surface != dark.surface
    assert light.text_primary != dark.text_primary
