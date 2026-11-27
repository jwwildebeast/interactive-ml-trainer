from src.palette import class_color_map, CATEGORICAL


def test_class_color_map_is_stable_and_cycles():
    labels = ["a", "b", "c"]
    mapping = class_color_map(labels)
    assert mapping["a"] == CATEGORICAL[0]
    assert mapping["b"] == CATEGORICAL[1]
    assert mapping["c"] == CATEGORICAL[2]
    assert len(set(mapping.values())) == 3


def test_class_color_map_cycles_past_palette_length():
    labels = [f"class_{i}" for i in range(len(CATEGORICAL) + 2)]
    mapping = class_color_map(labels)
    assert mapping[labels[0]] == mapping[labels[len(CATEGORICAL)]]
