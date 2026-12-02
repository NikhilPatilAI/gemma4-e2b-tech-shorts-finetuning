import pytest

from shorts_ft.eval.stats import cluster_bootstrap, outcome_rates, paired_difference


def test_point_estimate_is_the_pooled_mean():
    result = cluster_bootstrap([1, 0, 1, 1], ["a", "a", "b", "c"], n_boot=200, seed=0)
    assert result["point"] == 0.75
    assert result["clusters"] == 3
    assert result["rows"] == 4
    assert 0 <= result["low"] <= result["point"] <= result["high"] <= 1


def test_identical_values_give_a_zero_width_interval():
    result = cluster_bootstrap([0.5] * 10, list("aabbccddee"), n_boot=100, seed=0)
    assert result["low"] == result["high"] == 0.5


def test_bootstrap_is_reproducible_and_seed_dependent():
    values = [i % 3 for i in range(60)]
    clusters = [str(i // 4) for i in range(60)]
    first = cluster_bootstrap(values, clusters, n_boot=500, seed=1)
    assert first == cluster_bootstrap(values, clusters, n_boot=500, seed=1)
    assert first != cluster_bootstrap(values, clusters, n_boot=500, seed=2)


def test_clustered_interval_is_wider_than_treating_rows_as_independent():
    # Four rows per cluster, all equal inside a cluster: the real sample size is the number of clusters.
    values = [float(c % 2) for c in range(20) for _ in range(4)]
    grouped = [str(c) for c in range(20) for _ in range(4)]
    alone = [str(i) for i in range(80)]
    wide = cluster_bootstrap(values, grouped, n_boot=2000, seed=0)
    narrow = cluster_bootstrap(values, alone, n_boot=2000, seed=0)
    assert wide["high"] - wide["low"] > 1.5 * (narrow["high"] - narrow["low"])


def test_paired_difference():
    result = paired_difference([1, 1, 1, 0], [0, 0, 1, 0], ["a", "b", "c", "d"], n_boot=300, seed=0)
    assert result["point"] == 0.5


def test_outcome_rates_add_up():
    rates = outcome_rates(["win", "win", "tie", "loss"], ["a", "b", "c", "d"], n_boot=300, seed=0)
    assert {name: rates[name]["point"] for name in ("win", "tie", "loss")} == {
        "win": 0.5,
        "tie": 0.25,
        "loss": 0.25,
    }


def test_bad_inputs_fail():
    with pytest.raises(ValueError):
        cluster_bootstrap([], [], n_boot=10, seed=0)
    with pytest.raises(ValueError):
        cluster_bootstrap([1], ["a", "b"], n_boot=10, seed=0)
    with pytest.raises(ValueError):
        outcome_rates(["maybe"], ["a"], n_boot=10, seed=0)


def test_95_percent_interval_has_the_expected_width():
    # 100 independent clusters of a fair coin: the standard error is 0.05, so the 95% interval is
    # about 0.2 wide. A 50% interval would be about 0.07 wide.
    values = [float(i % 2) for i in range(100)]
    result = cluster_bootstrap(values, [str(i) for i in range(100)], n_boot=4000, seed=0)
    assert 0.16 < result["high"] - result["low"] < 0.24
