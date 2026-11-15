from eurocrops_reliability.external_protocol import select_region_class_protocol


def test_selection_maximizes_classes_before_samples() -> None:
    counts = {
        "PT11A": {1: 10, 2: 10},
        "PT11B": {1: 10, 2: 10},
        "PT16A": {1: 10, 2: 10},
        "PT17A": {1: 10, 2: 9, 3: 1000},
    }
    result = select_region_class_protocol(
        counts,
        {1, 2, 3},
        num_regions=3,
        min_class_samples_per_region=10,
        min_parent_regions=2,
    )
    selected = result["selected"]
    assert selected["regions"] == ["PT11A", "PT11B", "PT16A"]
    assert selected["eligible_classes"] == [1, 2]


def test_selection_enforces_parent_diversity() -> None:
    counts = {
        "PT11A": {1: 20},
        "PT11B": {1: 20},
        "PT11C": {1: 20},
        "PT16A": {1: 20},
        "PT17A": {1: 20},
    }
    result = select_region_class_protocol(
        counts,
        {1},
        num_regions=3,
        min_parent_regions=3,
    )
    assert len(result["selected"]["parent_regions"]) == 3
