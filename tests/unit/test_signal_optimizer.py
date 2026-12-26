"""Parameter search: real train/test separation, regimes, NaN scores and parallelism."""

import math

import numpy as np
import pandas as pd
import pytest

from imst_quant.trading.signal_optimizer import AdaptiveSignalOptimizer, SignalOptimizer


def _data(best):
    return pd.DataFrame({"best": [best] * 10})


def _closeness(params, data):
    """0 when w equals the data's best value, lower the further away."""
    return -abs(params["w"] - data["best"].mean())


def _nan_unless_two(params):  # module level so worker processes can import it
    return 1.0 if params["w"] == 2 else math.nan


def test_walk_forward_selects_on_train_and_scores_on_test():
    splits = [(_data(1), _data(2)), (_data(3), _data(3))]
    res = SignalOptimizer(_closeness).optimize_walk_forward({"w": [1, 2, 3]}, splits, verbose=False)
    assert [r["params"]["w"] for r in res.all_results] == [1, 3]
    assert [r["train_score"] for r in res.all_results] == [0, 0]
    assert [r["score"] for r in res.all_results] == [-1, 0]  # test data, not train
    assert res.best_params == {"w": 3}
    assert res.best_score == pytest.approx(-0.5)


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_nan_scores_never_win(n_jobs):
    res = SignalOptimizer(_nan_unless_two, n_jobs=n_jobs).optimize_grid(
        {"w": [1, 2, 3]}, verbose=False
    )
    assert res.best_params == {"w": 2}
    assert [r["params"]["w"] for r in res.all_results] == [1, 2, 3]


def test_all_nan_or_empty_grid_is_an_error():
    opt = SignalOptimizer(lambda p: math.nan)
    with pytest.raises(ValueError, match="produced a score"):
        opt.optimize_grid({"w": [1]}, verbose=False)
    with pytest.raises(ValueError, match="to test"):
        opt.optimize_grid({"w": []}, verbose=False)


def test_all_cores_option():
    assert 1 <= SignalOptimizer(_nan_unless_two, n_jobs=-1).n_jobs <= 61
    with pytest.raises(ValueError):
        SignalOptimizer(_nan_unless_two, n_jobs=0)


def test_random_search_respects_integer_ranges_and_seed():
    def run():
        return SignalOptimizer(lambda p: -p["x"]).optimize_random(
            {"w": (1, 3), "x": (0.0, 1.0)}, n_iterations=60, verbose=False, seed=7
        )

    first = run()
    windows = [r["params"]["w"] for r in first.all_results]
    assert set(windows) == {1, 2, 3} and all(type(w) is int for w in windows)
    assert first.all_results == run().all_results


def test_regimes_are_scored_on_their_own_blocks():
    data = pd.concat([_data(99).iloc[:3], _data(1), _data(5), _data(1)], ignore_index=True)
    opt = AdaptiveSignalOptimizer(
        _closeness,
        lambda d: "calm" if d["best"].mean() < 3 else "wild",
        {name: {"w": [1, 5]} for name in ("calm", "wild", "unseen")},
    )
    results = opt.optimize_by_regime(data, verbose=False, block_size=10)
    assert {k: v.best_params["w"] for k, v in results.items()} == {"calm": 1, "wild": 5}
    assert opt.get_adaptive_params(_data(5)) == {"w": 5}


def test_multi_objective_rejects_wrong_weight_count():
    with pytest.raises(ValueError):
        SignalOptimizer(np.sum).optimize_multi_objective(
            {"w": [1]}, [lambda p: 1.0, lambda p: 2.0], weights=[1.0], verbose=False
        )
