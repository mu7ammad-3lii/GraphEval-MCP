import pytest
from evals.stats import bootstrap_mean_ci, wilson_interval


def test_wilson_interval_bounds_and_edges() -> None:
    low, high = wilson_interval(9, 10)
    assert 0.5 < low < 0.6
    assert 0.95 < high < 1.0
    assert wilson_interval(0, 0) == (0.0, 0.0)
    assert wilson_interval(0, 5)[0] == 0.0
    assert wilson_interval(5, 5)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(6, 5)


def test_bootstrap_mean_ci_is_deterministic_and_bounded() -> None:
    values = [0.25, 0.5, 0.75, 1.0]
    first = bootstrap_mean_ci(values, resamples=500, seed=7)
    assert first == bootstrap_mean_ci(values, resamples=500, seed=7)
    assert first[0] <= sum(values) / len(values) <= first[1]
    assert bootstrap_mean_ci([0.4]) == (0.4, 0.4)
    assert bootstrap_mean_ci([]) == (0.0, 0.0)
    with pytest.raises(ValueError):
        bootstrap_mean_ci(values, confidence=1.0)
