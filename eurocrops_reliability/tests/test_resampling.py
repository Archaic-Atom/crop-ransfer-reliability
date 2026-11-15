import random

import pytest

from eurocrops_reliability.resampling import (
    bootstrap_mean_ci,
    cluster_bootstrap_mean_ci,
    hierarchical_bootstrap_mean_ci,
    percentile,
)


def test_percentile_interpolates() -> None:
    assert percentile([0.0, 10.0], 0.25) == pytest.approx(2.5)


def test_resampling_is_deterministic_for_fixed_seed() -> None:
    values = [1.0, 2.0, 3.0]
    assert bootstrap_mean_ci(values, 100, random.Random(7)) == bootstrap_mean_ci(
        values, 100, random.Random(7)
    )


def test_cluster_bootstrap_uses_cluster_means() -> None:
    values = {"large": [0.0] * 100, "small": [10.0]}
    lower, upper = cluster_bootstrap_mean_ci(values, 2_000, random.Random(11))
    assert lower == pytest.approx(0.0)
    assert upper == pytest.approx(10.0)


def test_hierarchical_bootstrap_resamples_both_levels() -> None:
    values = {"a": [0.0, 2.0], "b": [8.0, 10.0]}
    lower, upper = hierarchical_bootstrap_mean_ci(
        values, 2_000, random.Random(13)
    )
    assert lower < 5.0 < upper


@pytest.mark.parametrize(
    "function",
    [cluster_bootstrap_mean_ci, hierarchical_bootstrap_mean_ci],
)
def test_cluster_resampling_rejects_empty_clusters(function) -> None:
    with pytest.raises(ValueError):
        function({"empty": []}, 10, random.Random(1))
