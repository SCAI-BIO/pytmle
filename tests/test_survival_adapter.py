import numpy as np
import pytest

from tausurv.linear import CoxPH
from tausurv.predictor import CauseSpecificPredictor, CompetingRisksPredictor
from tausurv.trees import RandomSurvivalForest

from pytmle.get_initial_estimates import (
    _fit_survival_model,
    _handle_all_missing_columns,
    _predict_cumulative_hazard,
    _predict_survival,
    _prepare_survival_model,
)

from .conftest import get_mock_input_data


def _inputs(seed, n_samples=300):
    df = get_mock_input_data(n_samples=n_samples, seed=seed)
    X = df[["group", "x1", "x2", "x3"]].to_numpy(dtype=np.float32)
    event_times = df["event_time"].to_numpy()
    event_indicator = df["event_indicator"].to_numpy()
    return X, event_times, event_indicator


def test_single_event_model_stays_unwrapped(seed):
    X, event_times, event_indicator = _inputs(seed)
    binary_indicator = (event_indicator == 1).astype(int)
    jumps = np.unique(event_times)

    model = _prepare_survival_model(CoxPH(), binary_indicator)
    assert not isinstance(model, CompetingRisksPredictor)

    _fit_survival_model(
        model,
        X,
        event_times,
        binary_indicator,
        n_epochs=1,
        batch_size=32,
        verbose=False,
    )
    surv = _predict_survival(model, X[:20], jumps)
    cumhaz = _predict_cumulative_hazard(model, X[:20], jumps)

    assert surv.shape == (20, len(jumps))
    assert cumhaz.shape == (20, len(jumps), 1)
    assert np.all(cumhaz >= -1e-12)


def test_single_event_model_is_composed_per_cause(seed):
    X, event_times, event_indicator = _inputs(seed)
    jumps = np.unique(event_times)

    model = _prepare_survival_model(CoxPH(), event_indicator)
    assert isinstance(model, CauseSpecificPredictor)
    assert model.n_causes == 2

    _fit_survival_model(
        model,
        X,
        event_times,
        event_indicator,
        n_epochs=1,
        batch_size=32,
        verbose=False,
    )
    surv = _predict_survival(model, X[:20], jumps)
    cumhaz = _predict_cumulative_hazard(model, X[:20], jumps)
    cif = model.predict_cif(X[:20], times=jumps)

    assert surv.shape == (20, len(jumps))
    assert cumhaz.shape == (20, len(jumps), 2)
    assert cif.shape == (20, 2, len(jumps))
    assert np.all(cumhaz >= -1e-12)
    # Survival is the mass left after all causes.
    np.testing.assert_allclose(surv + cif.sum(axis=1), 1.0, atol=1e-10)


def test_non_tausurv_model_is_rejected(seed):
    _, _, event_indicator = _inputs(seed)
    with pytest.raises(TypeError, match="tausurv"):
        _prepare_survival_model(object(), event_indicator)


def test_all_missing_column_handling():
    X = np.arange(15, dtype=float).reshape(5, 3)
    X[:, 1] = np.nan

    removed = _handle_all_missing_columns(X, "remove")
    zeroed = _handle_all_missing_columns(X, "zero")

    assert removed.shape == (5, 2)
    assert np.isnan(removed).sum() == 0
    assert zeroed.shape == X.shape
    assert np.all(zeroed[:, 1] == 0.0)
    assert np.isnan(zeroed).sum() == 0


def test_rsf_predicts_beyond_training_maximum(seed):
    X, event_times, event_indicator = _inputs(seed, n_samples=200)
    jumps = np.append(np.unique(event_times), event_times.max() * 2.0)

    model = _prepare_survival_model(
        RandomSurvivalForest(n_estimators=10, seed=seed), event_indicator
    )
    _fit_survival_model(
        model,
        X,
        event_times,
        event_indicator,
        n_epochs=1,
        batch_size=32,
        verbose=False,
    )
    cumhaz = _predict_cumulative_hazard(model, X[:10], jumps)
    assert cumhaz.shape == (10, len(jumps), 2)
    assert np.all(np.isfinite(cumhaz))


def test_deephit_is_used_as_competing_risks_model(seed):
    pytest.importorskip("torch")
    from tausurv.discretization import time_grid
    from tausurv.nn import DeepHit, DeepHitConfig

    X, event_times, event_indicator = _inputs(seed)
    jumps = np.unique(event_times)
    grid = time_grid(event_times, event_indicator, n_bins=10)

    model = DeepHit(
        DeepHitConfig(in_features=X.shape[1], n_bins=len(grid), n_causes=2)
    )
    model.set_time_grid(grid)

    prepared = _prepare_survival_model(model, event_indicator)
    assert prepared is model

    _fit_survival_model(
        prepared,
        X,
        event_times,
        event_indicator,
        n_epochs=1,
        batch_size=64,
        verbose=False,
        seed=seed,
    )
    cumhaz = _predict_cumulative_hazard(prepared, X[:10], jumps)
    surv = _predict_survival(prepared, X[:10], jumps)
    assert cumhaz.shape == (10, len(jumps), 2)
    assert surv.shape == (10, len(jumps))
    assert np.all(np.isfinite(cumhaz))
    assert np.all((surv >= 0) & (surv <= 1))


def test_competing_risks_model_with_wrong_cause_count_is_rejected(seed):
    pytest.importorskip("torch")
    from tausurv.discretization import time_grid
    from tausurv.nn import DeepHit, DeepHitConfig

    _, event_times, event_indicator = _inputs(seed)
    grid = time_grid(event_times, event_indicator, n_bins=10)
    model = DeepHit(DeepHitConfig(in_features=4, n_bins=len(grid), n_causes=3))
    model.set_time_grid(grid)

    with pytest.raises(ValueError, match="n_causes"):
        _prepare_survival_model(model, event_indicator)
