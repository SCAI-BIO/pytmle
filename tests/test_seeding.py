import copy

import numpy as np
import pandas as pd
import pytest

from pytmle import PyTMLE
from pytmle.get_initial_estimates import (
    _stratified_kfold,
    fit_propensity_super_learner,
)

from .conftest import get_mock_input_data

COVARIATES = ["event_time", "event_indicator", "group", "x1", "x2", "x3"]
TARGET_TIMES = [1.0, 2.0, 3.0]
DRAW_COLUMNS = ["type", "Event", "Time", "Group", "Pt Est", "Converged"]


def _fit_bootstrap(inputs, seed):
    """Fit on a fresh deep copy, since the update mutates initial estimates."""
    data = inputs["data"][COVARIATES].copy()
    initial_estimates = copy.deepcopy(inputs["initial_estimates"])
    tmle = PyTMLE(
        data=data,
        target_times=TARGET_TIMES,
        initial_estimates=initial_estimates,
    )
    tmle.fit(
        max_updates=20,
        cv_folds=2,
        bootstrap=True,
        n_bootstrap=4,
        n_jobs=1,
        stratified_bootstrap=True,
        seed=seed,
    )
    return tmle


def _sorted_draws(tmle):
    return tmle._bootstrap_draws[DRAW_COLUMNS].sort_values(
        DRAW_COLUMNS, kind="mergesort"
    ).reset_index(drop=True)


def test_same_seed_reproduces_fit(mock_main_class_inputs):
    first = _fit_bootstrap(mock_main_class_inputs, seed=7)
    second = _fit_bootstrap(mock_main_class_inputs, seed=7)

    pd.testing.assert_frame_equal(_sorted_draws(first), _sorted_draws(second))
    assert first.seed == 7


def test_different_seed_changes_draws(mock_main_class_inputs):
    first = _fit_bootstrap(mock_main_class_inputs, seed=7)
    second = _fit_bootstrap(mock_main_class_inputs, seed=8)

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(_sorted_draws(first), _sorted_draws(second))


def test_bootstrap_seed_is_alias_and_warns(mock_main_class_inputs):
    data = mock_main_class_inputs["data"][COVARIATES].copy()
    initial_estimates = copy.deepcopy(mock_main_class_inputs["initial_estimates"])
    tmle = PyTMLE(
        data=data,
        target_times=TARGET_TIMES,
        initial_estimates=initial_estimates,
    )
    with pytest.warns(FutureWarning, match="bootstrap_seed"):
        tmle.fit(
            max_updates=20,
            cv_folds=2,
            bootstrap=True,
            n_bootstrap=4,
            n_jobs=1,
            stratified_bootstrap=True,
            bootstrap_seed=7,
        )

    reference = _fit_bootstrap(mock_main_class_inputs, seed=7)
    assert tmle.seed == 7
    pd.testing.assert_frame_equal(_sorted_draws(tmle), _sorted_draws(reference))


def test_seed_conflict_raises(mock_main_class_inputs):
    data = mock_main_class_inputs["data"][COVARIATES].copy()
    initial_estimates = copy.deepcopy(mock_main_class_inputs["initial_estimates"])
    tmle = PyTMLE(
        data=data,
        target_times=TARGET_TIMES,
        initial_estimates=initial_estimates,
    )
    with pytest.raises(ValueError, match="conflicting"):
        tmle.fit(seed=1, bootstrap_seed=2)


def test_default_propensity_learners_seeded(mock_main_class_inputs):
    df = mock_main_class_inputs["data"]
    X = df[["x1", "x2", "x3"]].to_numpy()
    y = df["group"].to_numpy()

    def fit(seed):
        propensity, _, _ = fit_propensity_super_learner(
            X=X,
            y=y,
            cv_folds=2,
            base_learners=None,
            return_model=False,
            verbose=0,
            seed=seed,
        )
        return propensity

    first = fit(11)
    second = fit(11)
    different = fit(12)

    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, different)


def test_stratified_kfold_is_seeded():
    X = np.arange(60).reshape(30, 2)
    y = np.array([0, 1] * 15)

    def splits(skf):
        return [
            (train.tolist(), test.tolist()) for train, test in skf.split(X, y)
        ]

    first = splits(_stratified_kfold(3, 7))
    second = splits(_stratified_kfold(3, 7))
    different = splits(_stratified_kfold(3, 8))
    unseeded = splits(_stratified_kfold(3, None))

    assert first == second
    assert first != different
    # Without a seed the historical unshuffled split is retained.
    assert unseeded == splits(_stratified_kfold(3, None))
    assert first != unseeded


def test_evalues_benchmark_accepts_root_seed(mock_main_class_inputs):
    """Spawned E-value seeds must be converted to integer fit seeds."""
    data = mock_main_class_inputs["data"][COVARIATES].copy()
    initial_estimates = copy.deepcopy(mock_main_class_inputs["initial_estimates"])
    tmle = PyTMLE(
        data=data,
        target_times=TARGET_TIMES,
        initial_estimates=initial_estimates,
        evalues_benchmark=True,
    )
    tmle.fit(max_updates=10, cv_folds=2, seed=7)

    results = tmle.evalues_benchmark.benchmarking_results
    assert results is not None
    assert set(results["benchmark_feature"]) == {"x1", "x2", "x3"}


@pytest.mark.slow
def test_default_library_reproducible(seed):
    df = get_mock_input_data(n_samples=200, seed=seed)

    def fit():
        tmle = PyTMLE(data=df.copy(), target_times=TARGET_TIMES)
        tmle.fit(
            cv_folds=2,
            max_updates=10,
            n_epochs=1,
            batch_size=64,
            seed=seed,
        )
        return tmle.predict("risks")

    pd.testing.assert_frame_equal(fit(), fit())
