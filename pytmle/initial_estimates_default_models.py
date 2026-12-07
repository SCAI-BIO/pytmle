import warnings
from typing import List, Tuple

import numpy as np
from tausurv.discretization import time_grid
from tausurv.linear import CoxPH
from tausurv.trees import RandomSurvivalForest

from ._random import _seed_int, _spawn


def _make_deephit(input_size: int, n_causes: int, grid: np.ndarray):
    """Build a tausurv DeepHit on a fixed time grid.

    The grid is set at construction so every cross-fitting fold reuses it:
    tausurv's ``fit_time_grid`` returns early when a grid is already set,
    which also avoids fold-specific quantile grids that can collapse below
    ``n_bins`` when event times are tied.
    """
    from tausurv.nn import DeepHit, DeepHitConfig

    model = DeepHit(
        DeepHitConfig(
            in_features=input_size,
            n_bins=len(grid),
            n_causes=n_causes,
        )
    )
    model.set_time_grid(grid)
    return model


def get_default_models(
    event_times,
    event_indicator,
    input_size,
    verbose=2,
    seed=None,
) -> Tuple[List, List]:
    """
    Get the default tausurv models for the initial estimates of the hazard
    functions: Vanilla DeepHit, CoxPH, and RandomSurvivalForest.

    ``seed`` deterministically splits into independent streams for the risk
    and censoring DeepHit and random-survival-forest models. ``None`` leaves
    the learners with their historical unseeded behaviour.
    """
    risk_seed, censoring_seed = _spawn(seed, 2)

    risk_models = []
    censoring_models = []

    # DeepHit model. Imported lazily because tausurv.nn requires torch, which
    # is an optional dependency; a missing torch must only drop DeepHit.
    try:
        grid = time_grid(event_times, event_indicator, n_bins=15)
        n_causes = len(np.unique(event_indicator)) - 1
        risk_models.append(
            _make_deephit(input_size, n_causes=n_causes, grid=grid)
        )
        censoring_models.append(
            _make_deephit(input_size, n_causes=1, grid=grid)
        )
    except (ImportError, ValueError) as e:
        if verbose >= 1:
            warnings.warn(
                f"Default DeepHit model not available: {e}. Will only cross-fit Cox PH and random survival forest.",
                UserWarning,
            )

    # CoxPH model
    risk_models.append(CoxPH())
    censoring_models.append(CoxPH())

    # Random survival forest
    risk_models.append(RandomSurvivalForest(seed=_seed_int(risk_seed)))
    censoring_models.append(RandomSurvivalForest(seed=_seed_int(censoring_seed)))

    return risk_models, censoring_models
