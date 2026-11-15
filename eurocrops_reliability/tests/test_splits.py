from collections import Counter

from eurocrops_reliability.splits import (
    audit_split,
    class_id,
    create_matched_random_controls,
    create_random_controls,
    create_spatial_folds,
)


def filename(region: str, parcel: int, label: int) -> str:
    return f"{region}_{parcel}_{label}.npz"


def synthetic_official_split() -> dict[str, list[str]]:
    files = [
        filename(region, parcel, label)
        for region_index, region in enumerate(("R1", "R2", "R3", "R4"))
        for label in (10, 20)
        for parcel in range(region_index * 100, region_index * 100 + 20)
    ]
    return {
        "train": files[::3],
        "val": files[1::3],
        "test": files[2::3],
    }


def test_official_split_has_region_overlap() -> None:
    audit = audit_split(synthetic_official_split())
    assert audit["region_overlap"]["test__train"] == ["R1", "R2", "R3", "R4"]


def test_spatial_folds_are_geographically_disjoint() -> None:
    folds, manifest = create_spatial_folds(synthetic_official_split(), ratios=(0.1,), seed=7)
    assert manifest["num_eligible_classes"] == 2
    assert len(folds) == 4
    for ratios in folds.values():
        split = ratios["ratio-0.10"]
        audit = audit_split(split)
        assert audit["region_overlap"]["test__train"] == []
        assert audit["region_overlap"]["test__unlabeled"] == []
        assert audit["region_overlap"]["test__val"] == []
        assert audit["region_overlap"]["train__val"] == []
        assert set(split["train"]).isdisjoint(split["unlabeled"])
        assert set(split["val"]).isdisjoint(split["val_unlabeled"])
        assert len(split["val"]) == 4
        assert len(split["val_unlabeled"]) == 36
        assert manifest["budget_semantics"]


def test_random_control_retains_official_geographic_overlap() -> None:
    official = synthetic_official_split()
    controls, manifest = create_random_controls(official, {10, 20}, ratios=(0.1,), seed=7)
    split = controls["ratio-0.10"]
    assert manifest["num_eligible_classes"] == 2
    assert set(split["train"]).isdisjoint(split["unlabeled"])
    assert set(split["val"]).isdisjoint(split["val_unlabeled"])
    assert len(split["val"]) < len(official["val"])
    assert set(split["val"]) | set(split["val_unlabeled"]) == set(official["val"])
    audit = audit_split(split)
    assert audit["region_overlap"]["test__train"]


def test_matched_random_control_preserves_cell_counts_and_parcels() -> None:
    folds, _ = create_spatial_folds(
        synthetic_official_split(), ratios=(0.1,), seed=7
    )
    controls, manifest = create_matched_random_controls(folds, seed=19)

    assert manifest["cells"] == len(folds)
    for fold_name, ratio_splits in folds.items():
        spatial = ratio_splits["ratio-0.10"]
        randomized = controls[fold_name]["ratio-0.10"]
        assert {item for files in spatial.values() for item in files} == {
            item for files in randomized.values() for item in files
        }
        for member in spatial:
            assert len(randomized[member]) == len(spatial[member])
            assert Counter(map(class_id, randomized[member])) == Counter(
                map(class_id, spatial[member])
            )
        assert audit_split(randomized)["region_overlap"]["test__train"]


def test_matched_random_control_is_deterministic() -> None:
    folds, _ = create_spatial_folds(
        synthetic_official_split(), ratios=(0.1,), seed=7
    )
    first, _ = create_matched_random_controls(folds, seed=19)
    second, _ = create_matched_random_controls(folds, seed=19)
    assert first == second
